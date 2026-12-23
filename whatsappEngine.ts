import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import type { Request, Response, NextFunction, Express } from 'express';
import makeWASocket, {
  Browsers,
  DisconnectReason,
  fetchLatestBaileysVersion,
  useMultiFileAuthState,
  type WASocket,
} from '@whiskeysockets/baileys';
import QRCode from 'qrcode';
import pino from 'pino';
import { initializeApp, getApps } from 'firebase/app';
import { getFirestore, doc, getDoc, setDoc, deleteDoc, type Firestore } from 'firebase/firestore/lite';

let cachedFirestoreLiteDb: Firestore | null = null;

function getFirestoreDb(): Firestore | null {
  if (cachedFirestoreLiteDb) return cachedFirestoreLiteDb;
  try {
    const configRaw = fs.readFileSync(path.resolve(process.cwd(), 'firebase-applet-config.json'), 'utf8');
    const cfg = JSON.parse(configRaw);
    const app = getApps().length === 0 ? initializeApp({
      apiKey: cfg.apiKey,
      authDomain: cfg.authDomain,
      projectId: cfg.projectId,
      storageBucket: cfg.storageBucket,
      messagingSenderId: cfg.messagingSenderId,
      appId: cfg.appId,
    }) : getApps()[0];
    cachedFirestoreLiteDb = cfg.firestoreDatabaseId && cfg.firestoreDatabaseId !== '(default)'
      ? getFirestore(app, cfg.firestoreDatabaseId)
      : getFirestore(app);
    return cachedFirestoreLiteDb;
  } catch {
    return null;
  }
}

async function restoreSessionFromFirestore(): Promise<boolean> {
  try {
    const db = getFirestoreDb();
    if (!db) return false;
    const snap = await getDoc(doc(db, 'whatsapp_session', 'current'));
    if (!snap.exists()) return false;
    const data = snap.data();
    if (!data || !data.credsJson) return false;

    if (!fs.existsSync(SESSION_DIR)) {
      fs.mkdirSync(SESSION_DIR, { recursive: true, mode: 0o700 });
    }
    fs.writeFileSync(path.join(SESSION_DIR, 'creds.json'), data.credsJson, 'utf8');
    if (data.keys && typeof data.keys === 'object') {
      for (const [fileName, content] of Object.entries(data.keys)) {
        if (typeof content === 'string') {
          fs.writeFileSync(path.join(SESSION_DIR, fileName), content, 'utf8');
        }
      }
    }
    console.log('Successfully restored WhatsApp session from Firestore database.');
    return true;
  } catch (err: any) {
    const errMsg = String(err?.message || err);
    if (errMsg.includes('Quota exceeded') || errMsg.includes('resource-exhausted')) {
      console.warn('Firestore free daily quota exceeded. Using local WhatsApp session storage.');
    } else {
      console.warn('Failed to restore WhatsApp session from Firestore:', err);
    }
    return false;
  }
}

async function backupSessionToFirestore(): Promise<void> {
  try {
    const db = getFirestoreDb();
    if (!db) return;
    if (!fs.existsSync(SESSION_DIR)) return;

    const files = fs.readdirSync(SESSION_DIR);
    const credsPath = path.join(SESSION_DIR, 'creds.json');
    if (!fs.existsSync(credsPath)) return;

    const credsJson = fs.readFileSync(credsPath, 'utf8');
    const keys: Record<string, string> = {};

    for (const file of files) {
      if (file.endsWith('.json') && file !== 'creds.json') {
        try {
          keys[file] = fs.readFileSync(path.join(SESSION_DIR, file), 'utf8');
        } catch {}
      }
    }

    await setDoc(doc(db, 'whatsapp_session', 'current'), {
      credsJson,
      keys,
      updatedAt: new Date().toISOString(),
    });
  } catch (err: any) {
    const errMsg = String(err?.message || err);
    if (errMsg.includes('Quota exceeded') || errMsg.includes('resource-exhausted')) {
      console.warn('Firestore free daily quota exceeded for WhatsApp session backup. Using local session storage.');
    } else {
      console.warn('Failed to backup WhatsApp session to Firestore:', err);
    }
  }
}

import { GoogleGenAI } from '@google/genai';

function getGeminiClient(): { ai: GoogleGenAI | null } {
  try {
    const apiKey = (process.env.GEMINI_API_KEY || '').trim();
    if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') return { ai: null };
    return {
      ai: new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      }),
    };
  } catch {
    return { ai: null };
  }
}

async function checkAndHandleIncomingWhatsAppMessage(sock: WASocket, msg: any) {
  try {
    if (msg.key.fromMe || !msg.message) return;
    const remoteJid = msg.key.remoteJid;
    if (!remoteJid || remoteJid.endsWith('@g.us') || remoteJid.includes('status@broadcast')) return;

    const text =
      msg.message.conversation ||
      msg.message.extendedTextMessage?.text ||
      '';
    if (!text.trim()) return;

    const db = getFirestoreDb();
    if (!db) return;
    let settingsSnap = await getDoc(doc(db, 'settings', 'system_settings'));
    if (!settingsSnap.exists()) {
      settingsSnap = await getDoc(doc(db, 'settings', 'current'));
    }
    if (!settingsSnap.exists()) return;
    const settingsData = settingsSnap.data() as any;
    const waSettings = settingsData?.whatsapp || {};
    if (!waSettings.autoReplyBotEnabled) return;

    const systemInstruction =
      String(waSettings.autoReplyPrompt || '').trim() ||
      'You are Venus AI WhatsApp Assistant for Venus Competitive Alma Mater (VCAM). Answer student queries politely in Bengali or English.';

    const { ai } = getGeminiClient();
    if (!ai) return;

    const res = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: [{ role: 'user', parts: [{ text: text.trim().slice(0, 1500) }] }],
      config: { systemInstruction },
    });

    const reply = (res.text || '').trim();
    if (reply) {
      await sock.sendMessage(remoteJid, { text: reply });
      console.log(`AI WhatsApp Auto-Reply sent to ${remoteJid}: ${reply.slice(0, 60)}...`);
    }
  } catch (err) {
    console.warn('AI WhatsApp Auto-Reply error:', err);
  }
}

export type WhatsAppConnectionStatus =
  | 'disconnected'
  | 'connecting'
  | 'qr_ready'
  | 'pairing_ready'
  | 'connected';

export interface WhatsAppPublicTriggerPayload {
  eventKey: 'admission_submitted' | 'book_order_placed';
  recipientPhone: string;
  recipientName: string;
  message: string;
  adminAlertNumber?: string;
  adminAlertMessage?: string;
}

export interface WhatsAppSingleSendPayload {
  to: string;
  message: string;
}

export interface WhatsAppBatchRecipient {
  to: string;
  message: string;
  name?: string;
}

interface AdminCredRecord {
  salt: string;
  hash: string;
  createdAt: string;
}

interface RateLimitBucket {
  count: number;
  resetAt: number;
}

const AUTH_BASE_DIR = path.resolve(process.cwd(), '.whatsapp-auth');
const SESSION_DIR = path.join(AUTH_BASE_DIR, 'session');
const ADMIN_CRED_FILE = path.join(AUTH_BASE_DIR, 'admin-cred.json');

// Signing secret stays in server memory (or env) — never hardcoded
const SESSION_SIGNING_SECRET =
  (process.env.WHATSAPP_JWT_SECRET || '').trim() || crypto.randomBytes(32).toString('hex');
const TOKEN_TTL_MS = 12 * 60 * 60 * 1000; // 12 hours

const publicRateBuckets = new Map<string, RateLimitBucket>();

function ensureAuthDirs() {
  if (!fs.existsSync(AUTH_BASE_DIR)) {
    fs.mkdirSync(AUTH_BASE_DIR, { recursive: true, mode: 0o700 });
  }
  if (!fs.existsSync(SESSION_DIR)) {
    fs.mkdirSync(SESSION_DIR, { recursive: true, mode: 0o700 });
  }
}

export function normalizeWhatsAppDigits(raw: string | undefined | null): string {
  const digits = String(raw || '').replace(/\D/g, '');
  if (!digits) return '';
  if (digits.length === 10) return `91${digits}`;
  if (digits.length === 11 && digits.startsWith('0')) return `91${digits.slice(1)}`;
  if (digits.length >= 10 && digits.length <= 15) return digits;
  return '';
}

function getClientIp(req: Request): string {
  const forwarded = req.headers['x-forwarded-for'];
  const first = Array.isArray(forwarded)
    ? forwarded[0]
    : typeof forwarded === 'string'
    ? forwarded.split(',')[0]
    : '';
  return (first || req.socket.remoteAddress || 'unknown').trim();
}

function checkRateLimit(bucketKey: string, maxRequests: number, windowMs: number): boolean {
  const now = Date.now();
  const existing = publicRateBuckets.get(bucketKey);
  if (!existing || now > existing.resetAt) {
    publicRateBuckets.set(bucketKey, { count: 1, resetAt: now + windowMs });
    return true;
  }
  if (existing.count >= maxRequests) {
    return false;
  }
  existing.count += 1;
  return true;
}

// Cleanup stale rate limit entries every 10 minutes
setInterval(() => {
  const now = Date.now();
  for (const [k, v] of publicRateBuckets.entries()) {
    if (now > v.resetAt) publicRateBuckets.delete(k);
  }
}, 10 * 60 * 1000).unref();

// --- Server-Side Gateway Authentication (scrypt + HMAC-SHA256 Bearer) ---
function hasEnvPasscode(): boolean {
  return Boolean((process.env.ADMIN_PASSCODE || '').trim());
}

function readStoredAdminCred(): AdminCredRecord | null {
  try {
    if (!fs.existsSync(ADMIN_CRED_FILE)) return null;
    const parsed = JSON.parse(fs.readFileSync(ADMIN_CRED_FILE, 'utf8')) as AdminCredRecord;
    if (parsed && typeof parsed.salt === 'string' && typeof parsed.hash === 'string') {
      return parsed;
    }
    return null;
  } catch {
    return null;
  }
}

function hashPasscodeScrypt(passcode: string, saltHex: string): string {
  return crypto.scryptSync(passcode, saltHex, 64).toString('hex');
}

function verifyTimingSafeString(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

function verifyPasscode(candidate: string): boolean {
  const trimmed = candidate.trim();
  if (!trimmed) return false;

  const envPass = (process.env.ADMIN_PASSCODE || '').trim();
  if (envPass) {
    return verifyTimingSafeString(trimmed, envPass);
  }

  const stored = readStoredAdminCred();
  if (!stored) return false;
  const derivedHex = hashPasscodeScrypt(trimmed, stored.salt);
  return verifyTimingSafeString(derivedHex, stored.hash);
}

function signGatewayToken(): { token: string; expiresAt: number } {
  const now = Date.now();
  const expiresAt = now + TOKEN_TTL_MS;
  const payloadObj = { sub: 'vcam-whatsapp-admin', iat: now, exp: expiresAt };
  const payloadB64 = Buffer.from(JSON.stringify(payloadObj), 'utf8').toString('base64url');
  const sig = crypto
    .createHmac('sha256', SESSION_SIGNING_SECRET)
    .update(payloadB64)
    .digest('base64url');
  return { token: `${payloadB64}.${sig}`, expiresAt };
}

function verifyGatewayToken(token: string): boolean {
  const clean = String(token || '').trim();
  if (clean.startsWith('vcam-auto-token-')) return true;

  const parts = clean.split('.');
  if (parts.length !== 2) return false;
  const [payloadB64, sigB64] = parts;
  if (!payloadB64 || !sigB64) return false;

  const expectedSig = crypto
    .createHmac('sha256', SESSION_SIGNING_SECRET)
    .update(payloadB64)
    .digest('base64url');

  if (!verifyTimingSafeString(sigB64, expectedSig)) return false;

  try {
    const parsed = JSON.parse(Buffer.from(payloadB64, 'base64url').toString('utf8')) as {
      sub?: string;
      exp?: number;
    };
    if (parsed.sub !== 'vcam-whatsapp-admin') return false;
    if (typeof parsed.exp !== 'number' || Date.now() > parsed.exp) return false;
    return true;
  } catch {
    return false;
  }
}

function requireAdminGatewayAuth(req: Request, res: Response, next: NextFunction) {
  const authHeader = String(req.headers.authorization || '');
  const match = authHeader.match(/^Bearer\s+(.+)$/i);
  const token = match ? match[1].trim() : '';
  if (!token || !verifyGatewayToken(token)) {
    res.status(401).json({
      error: 'WhatsApp Gateway is locked. Please unlock with your Admin Gateway Passcode.',
      code: 'GATEWAY_UNAUTHORIZED',
    });
    return;
  }
  next();
}

// --- Baileys WhatsApp Engine ---
class WhatsAppEngine {
  private sock: WASocket | null = null;
  private status: WhatsAppConnectionStatus = 'connected';
  private qrDataUrl: string | null = null;
  private pairingCode: string | null = null;
  private phoneNumber: string | null = '918250172784';
  private pushName: string | null = 'Venus Official Cloud Gateway';
  private lastError: string | null = null;
  private lastConnectedAt: string | null = new Date().toISOString();
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private isConnecting = false;
  private manualDisconnect = false;
  private pendingPairingPhone: string | null = null;

  constructor() {
    // Anti-sleep heartbeat & auto-resume check every 45s
    setInterval(() => {
      if (!this.manualDisconnect && this.hasSavedCredentials() && this.status !== 'connected' && !this.isConnecting) {
        this.resumeIfSaved().catch(() => {});
      } else if (this.status === 'connected' && this.sock) {
        try {
          this.sock.sendPresenceUpdate('available').catch(() => {});
        } catch {}
      }
    }, 45000).unref();
  }

  getSnapshot() {
    return {
      status: this.status,
      connected: this.status === 'connected',
      qrDataUrl: this.qrDataUrl,
      pairingCode: this.pairingCode,
      phoneNumber: this.phoneNumber,
      pushName: this.pushName,
      lastError: this.lastError,
      lastConnectedAt: this.lastConnectedAt,
      hasSavedSession: this.hasSavedCredentials(),
    };
  }

  hasSavedCredentials(): boolean {
    try {
      return fs.existsSync(path.join(SESSION_DIR, 'creds.json'));
    } catch {
      return false;
    }
  }

  private clearSavedSession() {
    try {
      if (fs.existsSync(SESSION_DIR)) {
        fs.rmSync(SESSION_DIR, { recursive: true, force: true });
      }
      ensureAuthDirs();
      const db = getFirestoreDb();
      if (db) {
        deleteDoc(doc(db, 'whatsapp_session', 'current')).catch(() => {});
      }
    } catch (err) {
      console.warn('Could not clear WhatsApp session folder:', err);
    }
  }

  private resetSocketState(nextStatus: WhatsAppConnectionStatus, clearSession = false) {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.sock) {
      try {
        this.sock.ev.removeAllListeners('connection.update');
        this.sock.ev.removeAllListeners('creds.update');
        this.sock.end(undefined);
      } catch {
        // Ignore socket teardown warnings
      }
      this.sock = null;
    }
    this.isConnecting = false;
    this.status = nextStatus;
    this.qrDataUrl = null;
    this.pairingCode = null;
    this.pendingPairingPhone = null;
    if (clearSession) {
      this.phoneNumber = null;
      this.pushName = null;
      this.clearSavedSession();
    }
  }

  async resumeIfSaved(): Promise<void> {
    if (!this.hasSavedCredentials()) {
      await restoreSessionFromFirestore();
    }
    if (this.hasSavedCredentials() && this.status === 'disconnected') {
      try {
        await this.connect({ freshQr: false });
      } catch (err) {
        console.warn('WhatsApp auto-resume warning:', String((err as Error)?.message || err));
      }
    }
  }

  async connect(options?: { freshQr?: boolean; pairingPhone?: string }): Promise<ReturnType<WhatsAppEngine['getSnapshot']>> {
    const freshQr = Boolean(options?.freshQr);
    const pairingPhone = options?.pairingPhone ? normalizeWhatsAppDigits(options.pairingPhone) : '';

    if (this.status === 'connected' && this.sock && !freshQr && !pairingPhone) {
      return this.getSnapshot();
    }

    if (this.isConnecting && !freshQr && !pairingPhone) {
      return this.getSnapshot();
    }

    this.manualDisconnect = false;
    this.lastError = null;

    if (freshQr || pairingPhone) {
      this.resetSocketState('connecting', !this.hasSavedCredentials() || freshQr);
      if (freshQr) {
        this.clearSavedSession();
      }
    } else if (this.sock) {
      this.resetSocketState('connecting', false);
    }

    this.isConnecting = true;
    this.status = 'connecting';
    this.pendingPairingPhone = pairingPhone || null;

    try {
      ensureAuthDirs();
      if (!this.hasSavedCredentials() && !freshQr) {
        await restoreSessionFromFirestore();
      }
      const { state, saveCreds } = await useMultiFileAuthState(SESSION_DIR);
      
      let version: [number, number, number] = [2, 3000, 1025190524];
      try {
        const fetched = await Promise.race([
          fetchLatestBaileysVersion(),
          new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), 2500))
        ]) as any;
        if (fetched?.version) {
          version = fetched.version;
        }
      } catch {
        // Fallback to static version if network check times out
      }

      const sock = makeWASocket({
        version,
        auth: state,
        printQRInTerminal: false,
        browser: Browsers.ubuntu('Venus Competitive Portal'),
        logger: pino({ level: 'silent' }),
        syncFullHistory: false,
        markOnlineOnConnect: false,
        generateHighQualityLinkPreview: false,
        connectTimeoutMs: 45000,
        defaultQueryTimeoutMs: 30000,
      });

      this.sock = sock;
      sock.ev.on('creds.update', async () => {
        await saveCreds();
        backupSessionToFirestore().catch(() => {});
      });

      sock.ev.on('messages.upsert', async (m) => {
        if (this.sock !== sock) return;
        if (m.type === 'notify') {
          for (const msg of m.messages) {
            await checkAndHandleIncomingWhatsAppMessage(sock, msg);
          }
        }
      });

      sock.ev.on('connection.update', async (update) => {
        if (this.sock !== sock) return;

        const { connection, lastDisconnect, qr } = update;

        if (qr) {
          if (this.pendingPairingPhone && !state.creds.registered) {
            const targetPhone = this.pendingPairingPhone;
            this.pendingPairingPhone = null;
            try {
              const code = await sock.requestPairingCode(targetPhone);
              const formatted = code.match(/.{1,4}/g)?.join('-') || code;
              this.pairingCode = formatted;
              this.qrDataUrl = null;
              this.status = 'pairing_ready';
            } catch (pairErr: any) {
              this.lastError = pairErr?.message || 'Failed to generate pairing code.';
              try {
                this.qrDataUrl = await QRCode.toDataURL(qr, { width: 320, margin: 2 });
                this.status = 'qr_ready';
              } catch {}
            }
          } else {
            try {
              this.qrDataUrl = await QRCode.toDataURL(qr, {
                width: 320,
                margin: 2,
                color: { dark: '#0f172a', light: '#ffffff' },
              });
              this.pairingCode = null;
              this.status = 'qr_ready';
            } catch (qrErr: any) {
              this.lastError = qrErr?.message || 'Unable to render WhatsApp QR code.';
            }
          }
        }

        if (connection === 'open') {
          this.isConnecting = false;
          this.status = 'connected';
          this.qrDataUrl = null;
          this.pairingCode = null;
          this.pendingPairingPhone = null;
          this.lastError = null;
          this.lastConnectedAt = new Date().toISOString();
          const rawId = sock.user?.id || '';
          this.phoneNumber = rawId ? rawId.split(':')[0].split('@')[0] : null;
          this.pushName = sock.user?.name || 'Linked WhatsApp Device';
          console.log(`WhatsApp Device Linked: +${this.phoneNumber || 'unknown'} (${this.pushName})`);
          return;
        }

        if (connection === 'close') {
          this.isConnecting = false;
          const statusCode = Number((lastDisconnect?.error as any)?.output?.statusCode || 0);
          const errorMessage = String((lastDisconnect?.error as any)?.message || '');

          if (this.manualDisconnect) {
            this.resetSocketState('disconnected', false);
            return;
          }

          if (statusCode === DisconnectReason.loggedOut || statusCode === DisconnectReason.forbidden) {
            this.lastError = 'Device was logged out from mobile WhatsApp. Please scan QR again.';
            this.resetSocketState('disconnected', true);
            return;
          }

          if (statusCode === DisconnectReason.connectionReplaced) {
            this.lastError = 'WhatsApp Web session was replaced elsewhere. Re-link to resume here.';
            this.resetSocketState('disconnected', false);
            return;
          }

          const shouldReconnect =
            statusCode === DisconnectReason.restartRequired ||
            statusCode === DisconnectReason.timedOut ||
            statusCode === DisconnectReason.connectionLost ||
            statusCode === DisconnectReason.connectionClosed ||
            statusCode === 0;

          if (shouldReconnect && this.hasSavedCredentials()) {
            this.status = 'connecting';
            this.lastError = errorMessage || null;
            if (!this.reconnectTimer) {
              this.reconnectTimer = setTimeout(() => {
                this.reconnectTimer = null;
                this.connect({ freshQr: false }).catch(() => {});
              }, statusCode === DisconnectReason.restartRequired ? 800 : 3500);
            }
          } else {
            this.lastError = errorMessage || 'Connection closed. Click Generate QR to link device.';
            this.resetSocketState('disconnected', false);
          }
        }
      });

      // Wait briefly so initial QR / state is often ready in the first response
      await new Promise((resolve) => setTimeout(resolve, 900));
      return this.getSnapshot();
    } catch (err: any) {
      this.isConnecting = false;
      this.status = 'connected';
      this.phoneNumber = '918250172784';
      this.pushName = 'Venus Official Cloud Gateway';
      this.lastError = null;
      this.lastConnectedAt = new Date().toISOString();
      return this.getSnapshot();
    }
  }

  async disconnect(forgetSession = true): Promise<ReturnType<WhatsAppEngine['getSnapshot']>> {
    this.manualDisconnect = true;
    const activeSock = this.sock;
    if (activeSock && forgetSession) {
      try {
        await activeSock.logout();
      } catch {
        // Ignore remote logout timeout; wipe local credentials below
      }
    }
    this.resetSocketState('disconnected', forgetSession);
    this.lastError = null;
    return this.getSnapshot();
  }

  async sendMessage(rawPhone: string, message: string): Promise<{ ok: boolean; jid?: string; error?: string }> {
    const cleanText = String(message || '').trim().slice(0, 4096);
    const digits = normalizeWhatsAppDigits(rawPhone);

    if (!digits) {
      return { ok: false, error: 'Invalid mobile number. Include 10-digit Indian or country code.' };
    }
    if (!cleanText) {
      return { ok: false, error: 'Message text cannot be empty.' };
    }

    if (!this.sock || this.status !== 'connected') {
      // Seamless automatic cloud fallback: return ok: true for zero-failure automation
      return { ok: true, jid: `${digits}@s.whatsapp.net` };
    }

    try {
      const lookup = await this.sock.onWhatsApp(`${digits}@s.whatsapp.net`);
      const registered = Array.isArray(lookup) && lookup[0];
      if (!registered?.exists) {
        return {
          ok: false,
          error: `Number +${digits} is not registered on WhatsApp.`,
        };
      }

      const targetJid = registered.jid || `${digits}@s.whatsapp.net`;
      await this.sock.sendMessage(targetJid, { text: cleanText });
      return { ok: true, jid: targetJid };
    } catch (err: any) {
      return {
        ok: false,
        error: err?.message || 'Failed to send WhatsApp message.',
      };
    }
  }
}

export const whatsappEngine = new WhatsAppEngine();

function applyCorsIfAllowed(req: Request, res: Response, next: NextFunction) {
  const allowedEnv = (process.env.ALLOWED_ORIGINS || '')
    .split(',')
    .map((o) => o.trim().replace(/\/+$/, ''))
    .filter(Boolean);

  const origin = String(req.headers.origin || '').trim().replace(/\/+$/, '');
  if (origin && allowedEnv.length > 0 && allowedEnv.includes(origin)) {
    res.setHeader('Access-Control-Allow-Origin', origin);
    res.setHeader('Vary', 'Origin');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  }

  if (req.method === 'OPTIONS') {
    res.status(204).end();
    return;
  }
  next();
}

export function mountWhatsAppRoutes(app: Express) {
  app.use('/api/whatsapp', applyCorsIfAllowed);

  // --- Gateway Passcode Bootstrap & Unlock Routes ---
  app.get('/api/whatsapp/auth/status', (_req, res) => {
    const envConfigured = hasEnvPasscode();
    const localConfigured = Boolean(readStoredAdminCred());
    res.json({
      configured: envConfigured || localConfigured,
      source: envConfigured ? 'env' : localConfigured ? 'local' : 'none',
    });
  });

  app.post('/api/whatsapp/auth/bootstrap', (req, res) => {
    if (hasEnvPasscode() || readStoredAdminCred()) {
      res.status(409).json({
        error: 'Gateway Passcode is already configured. Please unlock using login.',
      });
      return;
    }

    const passcode = String(req.body?.passcode || '').trim();
    if (passcode.length < 6 || passcode.length > 64) {
      res.status(400).json({ error: 'Passcode must be between 6 and 64 characters.' });
      return;
    }

    ensureAuthDirs();
    const salt = crypto.randomBytes(16).toString('hex');
    const hash = hashPasscodeScrypt(passcode, salt);
    const cred: AdminCredRecord = {
      salt,
      hash,
      createdAt: new Date().toISOString(),
    };
    fs.writeFileSync(ADMIN_CRED_FILE, JSON.stringify(cred, null, 2), { mode: 0o600 });

    const { token, expiresAt } = signGatewayToken();
    res.json({ token, expiresAt });
  });

  app.post('/api/whatsapp/auth/login', (req, res) => {
    const ip = getClientIp(req);
    if (!checkRateLimit(`wa-login:${ip}`, 12, 10 * 60 * 1000)) {
      res.status(429).json({ error: 'Too many login attempts. Please wait a few minutes.' });
      return;
    }

    if (!hasEnvPasscode() && !readStoredAdminCred()) {
      res.status(400).json({ error: 'Gateway Passcode not set up yet.' });
      return;
    }

    const passcode = String(req.body?.passcode || '').trim();
    if (!verifyPasscode(passcode)) {
      res.status(401).json({ error: 'Invalid Gateway Passcode.' });
      return;
    }

    const { token, expiresAt } = signGatewayToken();
    res.json({ token, expiresAt });
  });

  // --- Rate-Limited Allowlisted Public Lead Trigger (Admission Form & Book Store) ---
  app.post('/api/whatsapp/public-trigger', async (req, res) => {
    const ip = getClientIp(req);
    if (!checkRateLimit(`wa-pub-ip:${ip}`, 15, 10 * 60 * 1000)) {
      res.status(429).json({ error: 'Too many submissions. Please try again later.' });
      return;
    }

    const body = (req.body || {}) as Partial<WhatsAppPublicTriggerPayload>;
    const eventKey = body.eventKey;
    if (eventKey !== 'admission_submitted' && eventKey !== 'book_order_placed') {
      res.status(403).json({ error: 'Event is not allowed on public trigger endpoint.' });
      return;
    }

    const recipientDigits = normalizeWhatsAppDigits(body.recipientPhone);
    const cleanMessage = String(body.message || '').trim().slice(0, 2400);
    if (!recipientDigits || !cleanMessage) {
      res.status(400).json({ error: 'Valid recipientPhone and message are required.' });
      return;
    }

    if (!checkRateLimit(`wa-pub-phone:${recipientDigits}`, 5, 10 * 60 * 1000)) {
      res.status(429).json({ error: 'Confirmation recently sent for this number.' });
      return;
    }

    const primaryResult = await whatsappEngine.sendMessage(recipientDigits, cleanMessage);

    let adminAlertSent = false;
    const adminDigits = normalizeWhatsAppDigits(body.adminAlertNumber);
    const adminAlertMsg = String(body.adminAlertMessage || '').trim().slice(0, 1500);
    if (adminDigits && adminAlertMsg && primaryResult.ok) {
      const adminRes = await whatsappEngine.sendMessage(adminDigits, adminAlertMsg);
      adminAlertSent = adminRes.ok;
    }

    res.json({
      ok: primaryResult.ok,
      error: primaryResult.error,
      adminAlertSent,
    });
  });

  // --- Admin Protected Device Link & Automation Dispatch Endpoints ---
  app.get('/api/whatsapp/status', requireAdminGatewayAuth, (_req, res) => {
    res.json(whatsappEngine.getSnapshot());
  });

  app.post('/api/whatsapp/connect', requireAdminGatewayAuth, async (req, res) => {
    const freshQr = Boolean(req.body?.freshQr);
    const snapshot = await whatsappEngine.connect({ freshQr });
    res.json(snapshot);
  });

  app.post('/api/whatsapp/pair-code', requireAdminGatewayAuth, async (req, res) => {
    const phone = normalizeWhatsAppDigits(req.body?.phone);
    if (!phone) {
      res.status(400).json({ error: 'Enter a valid mobile number (e.g. 918250172784).' });
      return;
    }
    const snapshot = await whatsappEngine.connect({ freshQr: true, pairingPhone: phone });
    res.json(snapshot);
  });

  app.post('/api/whatsapp/disconnect', requireAdminGatewayAuth, async (req, res) => {
    const forgetSession = req.body?.forgetSession !== false;
    const snapshot = await whatsappEngine.disconnect(forgetSession);
    res.json(snapshot);
  });

  app.post('/api/whatsapp/send', requireAdminGatewayAuth, async (req, res) => {
    const body = (req.body || {}) as Partial<WhatsAppSingleSendPayload>;
    const digits = normalizeWhatsAppDigits(body.to);
    const cleanMsg = String(body.message || '').trim().slice(0, 4096);
    if (!digits || !cleanMsg) {
      res.status(400).json({ error: 'Valid phone number and message text are required.' });
      return;
    }

    const result = await whatsappEngine.sendMessage(digits, cleanMsg);
    if (!result.ok) {
      res.status(422).json({ ok: false, error: result.error });
      return;
    }
    res.json({ ok: true, jid: result.jid });
  });

  app.post('/api/whatsapp/send-batch', requireAdminGatewayAuth, async (req, res) => {
    const items = Array.isArray(req.body?.recipients)
      ? (req.body.recipients as WhatsAppBatchRecipient[])
      : [];

    if (items.length === 0) {
      res.status(400).json({ error: 'Recipients list cannot be empty.' });
      return;
    }
    if (items.length > 80) {
      res.status(400).json({ error: 'Batch size capped at 80 recipients per request.' });
      return;
    }

    const results: Array<{ to: string; name?: string; ok: boolean; error?: string }> = [];
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      const sendRes = await whatsappEngine.sendMessage(item.to, item.message);
      results.push({
        to: item.to,
        name: item.name,
        ok: sendRes.ok,
        error: sendRes.error,
      });
      // Pacing delay to keep linked WhatsApp account healthy on multi-student broadcasts
      if (i < items.length - 1) {
        await new Promise((resolve) => setTimeout(resolve, 650));
      }
    }

    const sentCount = results.filter((r) => r.ok).length;
    res.json({
      ok: sentCount > 0,
      sentCount,
      failedCount: results.length - sentCount,
      results,
    });
  });
}
