import 'dotenv/config';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import express from 'express';
import { WebSocketServer, WebSocket } from 'ws';
import { mountWhatsAppRoutes, whatsappEngine } from './server/whatsappEngine.ts';
import {
  extractAiConfigFromHeadersAndBody,
  extractJsonText,
  generateWithUniversalAi,
  getAiErrStatus,
  resolveAiCandidates,
} from './server/universalAi.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

// Erasable TypeScript interfaces only (compatible with both tsx and Node v22 native type-stripping)
interface RoomParticipant {
  peerId: string;
  studentId: string;
  name: string;
  role: 'host' | 'student';
  avatarUrl: string;
  course: string;
  categoryGroup: string;
  micMuted: boolean;
  videoOff: boolean;
  screenSharing: boolean;
  handRaised: boolean;
  lowBandwidth: boolean;
  joinedAt: number;
  lastSeen: number;
  connected: boolean;
}

interface RoomChatMessage {
  id: string;
  senderPeerId: string;
  senderName: string;
  senderRole: 'host' | 'student';
  text: string;
  timestamp: number;
}

interface ClassroomRoom {
  roomId: string;
  title: string;
  subject: string;
  categoryGroup: string;
  hostName: string;
  status: 'live' | 'ended';
  startedAt: number;
  endedAt: number | null;
  muteAllActive: boolean;
  spotlightPeerId: string | null;
  participants: Map<string, RoomParticipant>;
  messages: RoomChatMessage[];
  lastActivityAt: number;
}

interface ExtendedWebSocket extends WebSocket {
  isAlive: boolean;
  peerId: string | null;
  roomId: string | null;
}

const rooms = new Map<string, ClassroomRoom>();
// Active socket lookup by `${roomId}::${peerId}`
const peerSockets = new Map<string, ExtendedWebSocket>();
// Grace-period eviction timers so brief network drops during 2-hour+ lectures never kick users out
const disconnectTimers = new Map<string, ReturnType<typeof setTimeout>>();

const DISCONNECT_GRACE_MS = 30000;
const HEARTBEAT_INTERVAL_MS = 15000;
const ENDED_ROOM_RETENTION_MS = 60 * 60 * 1000;

function socketKey(roomId: string, peerId: string): string {
  return `${roomId}::${peerId}`;
}

function getOrCreateRoom(
  roomId: string,
  meta?: { title?: string; subject?: string; categoryGroup?: string; hostName?: string }
): ClassroomRoom {
  const existing = rooms.get(roomId);
  if (existing) {
    if (meta?.title && !existing.title) existing.title = meta.title;
    if (meta?.subject && !existing.subject) existing.subject = meta.subject;
    if (meta?.categoryGroup && !existing.categoryGroup) existing.categoryGroup = meta.categoryGroup;
    if (meta?.hostName && !existing.hostName) existing.hostName = meta.hostName;
    // Allow host to reopen a room cleanly if starting a new session
    if (existing.status === 'ended' && meta?.title) {
      existing.status = 'live';
      existing.endedAt = null;
      existing.startedAt = Date.now();
    }
    existing.lastActivityAt = Date.now();
    return existing;
  }

  const created: ClassroomRoom = {
    roomId,
    title: meta?.title || 'Live Interactive Class',
    subject: meta?.subject || 'Competitive Exam Special',
    categoryGroup: meta?.categoryGroup || 'All Categories',
    hostName: meta?.hostName || 'Suman Bhattacharjee',
    status: 'live',
    startedAt: Date.now(),
    endedAt: null,
    muteAllActive: false,
    spotlightPeerId: null,
    participants: new Map(),
    messages: [],
    lastActivityAt: Date.now(),
  };
  rooms.set(roomId, created);
  return created;
}

function serializeRoom(room: ClassroomRoom) {
  return {
    roomId: room.roomId,
    title: room.title,
    subject: room.subject,
    categoryGroup: room.categoryGroup,
    hostName: room.hostName,
    status: room.status,
    startedAt: room.startedAt,
    endedAt: room.endedAt,
    muteAllActive: room.muteAllActive,
    spotlightPeerId: room.spotlightPeerId,
    participants: Array.from(room.participants.values()),
    messages: room.messages,
    serverTime: Date.now(),
  };
}

function sendJson(ws: WebSocket | undefined | null, payload: unknown) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  try {
    ws.send(JSON.stringify(payload));
  } catch {
    // Ignore transient send errors
  }
}

function broadcastToRoom(roomId: string, payload: unknown, excludePeerId?: string) {
  const room = rooms.get(roomId);
  if (!room) return;
  for (const participant of room.participants.values()) {
    if (excludePeerId && participant.peerId === excludePeerId) continue;
    const sock = peerSockets.get(socketKey(roomId, participant.peerId));
    sendJson(sock, payload);
  }
}

function removePeerFromRoom(roomId: string, peerId: string, reason = 'left') {
  const key = socketKey(roomId, peerId);
  const timer = disconnectTimers.get(key);
  if (timer) {
    clearTimeout(timer);
    disconnectTimers.delete(key);
  }
  peerSockets.delete(key);

  const room = rooms.get(roomId);
  if (!room) return;
  const existed = room.participants.delete(peerId);
  if (existed) {
    if (room.spotlightPeerId === peerId) {
      room.spotlightPeerId = null;
    }
    broadcastToRoom(roomId, {
      type: 'participant-left',
      roomId,
      peerId,
      reason,
      serverTime: Date.now(),
    });
  }
  room.lastActivityAt = Date.now();
}

interface AiChatHistoryItem {
  role: 'user' | 'model';
  text: string;
}

interface WebSearchSource {
  title: string;
  uri: string;
}

interface LiveWebContextResult {
  snippets: string[];
  sources: WebSearchSource[];
}

function stripHtmlAndEntities(input: string): string {
  return String(input || '')
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

function getErrStatus(err: unknown): number {
  return getAiErrStatus(err);
}

function shouldRunLiveWebSearch(text: string): boolean {
  const t = text.trim();
  if (!t || t.length < 4) return false;
  // Always search for time-sensitive, GK, politics, recent events, appointments, sports, or factual WHO/WHAT/WHEN queries
  return /[\u0980-\u09FF\u0900-\u097F]|\b(current|present|now|latest|recent|today|new|2024|2025|2026|2027|who is|chief minister|prime minister|governor|president|minister|election|winner|capital|ceo|chairman|result|award|nobel|olympic|ipl|world cup|gk|affairs|bortoman|bartaman|mukhyamantri|mukhyomontri|prodhanmontri|pradhanmantri|rajyapal|ke|kobe|kothay|kothai)\b/i.test(
    t
  );
}

async function fetchGoogleNewsRss(query: string, hl: string, ceid: string): Promise<{
  snippets: string[];
  sources: WebSearchSource[];
}> {
  const url = `https://news.google.com/rss/search?q=${encodeURIComponent(query)}&hl=${hl}&gl=IN&ceid=${ceid}`;
  const res = await fetch(url, {
    signal: AbortSignal.timeout(3200),
    headers: { 'User-Agent': 'Mozilla/5.0 (compatible; VCAMBot/1.0)' },
  });
  if (!res.ok) return { snippets: [], sources: [] };
  const xml = await res.text();
  const itemMatches = xml.match(/<item>[\s\S]*?<\/item>/g) || [];
  const snippets: string[] = [];
  const sources: WebSearchSource[] = [];

  for (const itemXml of itemMatches.slice(0, 6)) {
    const title = stripHtmlAndEntities((itemXml.match(/<title>([\s\S]*?)<\/title>/) || [])[1] || '');
    const link = stripHtmlAndEntities((itemXml.match(/<link>([\s\S]*?)<\/link>/) || [])[1] || '');
    const pubDate = stripHtmlAndEntities((itemXml.match(/<pubDate>([\s\S]*?)<\/pubDate>/) || [])[1] || '');
    const sourceName = stripHtmlAndEntities(
      (itemXml.match(/<source[^>]*>([\s\S]*?)<\/source>/) || [])[1] || ''
    );
    if (title) {
      snippets.push(`[News${pubDate ? ` · ${pubDate.slice(0, 16)}` : ''}] ${title}`);
      if (link && link.startsWith('http')) {
        sources.push({
          title: sourceName ? `${sourceName}: ${title.slice(0, 48)}` : title.slice(0, 55),
          uri: link,
        });
      }
    }
  }
  return { snippets, sources };
}

async function fetchWikipediaSearch(query: string, lang: 'en' | 'bn'): Promise<{
  snippets: string[];
  sources: WebSearchSource[];
}> {
  const apiUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(
    query
  )}&srlimit=3&format=json&utf8=1`;
  const res = await fetch(apiUrl, {
    signal: AbortSignal.timeout(3000),
    headers: { 'User-Agent': 'VenusCompetitiveAlmaMater/1.0' },
  });
  if (!res.ok) return { snippets: [], sources: [] };
  const data = (await res.json()) as {
    query?: { search?: Array<{ title?: string; snippet?: string }> };
  };
  const results = Array.isArray(data?.query?.search) ? data.query.search : [];
  const snippets: string[] = [];
  const sources: WebSearchSource[] = [];

  for (const hit of results.slice(0, 2)) {
    const title = String(hit?.title || '').trim();
    const snippet = stripHtmlAndEntities(String(hit?.snippet || ''));
    if (title && snippet) {
      snippets.push(`[Wikipedia (${lang.toUpperCase()}): ${title}] ${snippet}`);
      sources.push({
        title: `Wikipedia: ${title}`,
        uri: `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(title.replace(/\s+/g, '_'))}`,
      });
    }
  }
  return { snippets, sources };
}

async function fetchLiveWebContext(query: string): Promise<LiveWebContextResult> {
  if (!shouldRunLiveWebSearch(query)) {
    return { snippets: [], sources: [] };
  }

  const hasBengali = /[\u0980-\u09FF]/.test(query);
  const currentYear = new Date().getFullYear();
  const newsQuery = `${query} ${currentYear}`;

  const tasks: Array<Promise<{ snippets: string[]; sources: WebSearchSource[] }>> = [
    fetchGoogleNewsRss(newsQuery, hasBengali ? 'bn' : 'en-IN', hasBengali ? 'IN:bn' : 'IN:en').catch(() => ({
      snippets: [],
      sources: [],
    })),
    fetchWikipediaSearch(query, hasBengali ? 'bn' : 'en').catch(() => ({
      snippets: [],
      sources: [],
    })),
  ];

  if (hasBengali) {
    tasks.push(
      fetchGoogleNewsRss(`${query} latest news ${currentYear}`, 'en-IN', 'IN:en').catch(() => ({
        snippets: [],
        sources: [],
      }))
    );
  }

  const results = await Promise.all(tasks);
  const seenUrls = new Set<string>();
  const snippets: string[] = [];
  const sources: WebSearchSource[] = [];

  for (const r of results) {
    for (const s of r.snippets) {
      if (!snippets.includes(s)) snippets.push(s);
    }
    for (const src of r.sources) {
      if (src.uri && !seenUrls.has(src.uri)) {
        seenUrls.add(src.uri);
        sources.push(src);
      }
    }
  }

  return {
    snippets: snippets.slice(0, 8),
    sources: sources.slice(0, 5),
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '4mb' }));

  // Mount WhatsApp Device-Linking & Automation API routes
  mountWhatsAppRoutes(app);
  whatsappEngine.resumeIfSaved().catch(() => {});

  // --- ADMIN AI CONNECTION TEST (Any Provider) ---
  app.post('/api/ai/test', async (req, res) => {
    const aiConfig = extractAiConfigFromHeadersAndBody(
      (name) => {
        const val = req.headers[name];
        return Array.isArray(val) ? val[0] : val;
      },
      req.body
    );
    const { candidates, error: keyError } = resolveAiCandidates(aiConfig);
    if (candidates.length === 0) {
      res.status(400).json({ ok: false, error: keyError || 'Please enter a valid API key.' });
      return;
    }

    try {
      const result = await generateWithUniversalAi(aiConfig, {
        systemInstruction: 'Respond with exactly: OK',
        userPrompt: 'Connection test. Reply with OK.',
        maxTokens: 32,
        temperature: 0,
        tryGoogleSearch: false,
      });
      res.json({
        ok: true,
        provider: result.provider,
        model: result.model,
        sampleReply: result.text.slice(0, 60),
      });
    } catch (err: any) {
      const status = getErrStatus(err);
      res.status(status >= 400 && status < 600 ? status : 500).json({
        ok: false,
        error: err?.message || 'Failed to connect with the provided AI API key.',
      });
    }
  });

  // --- VENUS AI ASSISTANT (Universal Multi-Provider + Live Web Search) ---
  app.post('/api/ai/assistant', async (req, res) => {
    const aiConfig = extractAiConfigFromHeadersAndBody(
      (name) => {
        const val = req.headers[name];
        return Array.isArray(val) ? val[0] : val;
      },
      req.body
    );
    const { candidates, error: keyError } = resolveAiCandidates(aiConfig);
    if (candidates.length === 0) {
      res.status(503).json({ error: keyError || 'AI service unavailable' });
      return;
    }

    const message = String(req.body?.message || '').trim();
    if (!message) {
      res.status(400).json({ error: 'Please type a question before sending.' });
      return;
    }

    const rawHistory: AiChatHistoryItem[] = Array.isArray(req.body?.history)
      ? req.body.history
      : [];
    const studentName = String(req.body?.studentContext?.name || '').trim();
    const studentCourse = String(req.body?.studentContext?.course || '').trim();
    const liveClassTitle = String(req.body?.liveClassContext?.title || '').trim();
    const liveClassSubject = String(req.body?.liveClassContext?.subject || '').trim();

    const contextLines: string[] = [];
    if (studentName) contextLines.push(`Student Name: ${studentName}`);
    if (studentCourse) contextLines.push(`Enrolled Batch/Course: ${studentCourse}`);
    if (liveClassTitle) {
      contextLines.push(
        `Currently attending Live Class: "${liveClassTitle}"${liveClassSubject ? ` (Subject: ${liveClassSubject})` : ''}`
      );
    }

    const todayStr = new Date().toISOString().split('T')[0];
    const webContext = await fetchLiveWebContext(message);

    const systemInstruction = [
      'You are "Venus AI Assistant", the official smart academic AI tutor and student support assistant for Venus Competitive Alma Mater (VCAM), mentored by Suman Bhattacharjee in Murshidabad, West Bengal.',
      `Current Date: ${todayStr}.`,
      '',
      'CRITICAL MULTILINGUAL RULE (HIGHEST PRIORITY):',
      '1. Detect the EXACT language and script of the user\'s latest question and respond ENTIRELY in that same language and script.',
      '2. If the user writes in Bengali script (বাংলা), respond in clear, natural Bengali script (বাংলা).',
      '3. If the user writes in Banglish (Bengali words written in English/Roman script, e.g. "math er shortcut ki", "percentage kivabe korbo", "ei question ta bujhiye dao"), respond naturally in Banglish (Roman Bengali) matching their tone.',
      '4. If the user writes in Hindi script (हिन्दी) or Hinglish, respond in Hindi script or Hinglish respectively.',
      '5. If the user writes in English, respond in clear English.',
      '6. Only switch language if the user explicitly asks you to translate or reply in a specific language.',
      '',
      'LIVE WEB SEARCH & CURRENT FACTS VERIFICATION RULE (CRITICAL):',
      `- Today is ${todayStr}. NEVER rely solely on outdated training memory for current political officeholders or recent events.`,
      '- Use the LIVE WEB SEARCH RESULTS supplied below (or Google Search results if available) as the primary up-to-date source of truth for current Chief Ministers, Ministers, Governors, election winners, appointments, awards, or recent news as of today.',
      '- If live web results show recent changes or updates after your static training cutoff, prioritize the verified recent information clearly and transparently.',
      '',
      'ACADEMIC & INSTITUTE EXPERTISE:',
      '- Competitive exams: WBP Constable & SI, Kolkata Police, WBCS, WBPSC Clerkship & Food SI, SSC GD / CGL / CHSL / MTS, Railway NTPC & Group D, WB Primary TET.',
      '- Subjects: Mathematics (show shortcut tricks + step-by-step calculation), Reasoning & GI, English Grammar & Vocabulary, Indian History, Geography, Polity & Constitution, Economy, General Science, West Bengal Special GK, and Current Affairs.',
      '- Verified Institute Facts: Name: Venus Competitive Alma Mater (VCAM); Chief Mentor: Suman Bhattacharjee; Address: Pilkhana BSF Camp More, Murshidabad, Roshanbagh, West Bengal; Contact: +91 82501 72784; Email: venuscompetitivealmamater@gmail.com.',
      '- Format answers cleanly with short steps, bullet points, or key formulas so students on mobile screens can read easily. Never invent fake dates or fees; if unsure about an unannounced schedule, advise checking the Portal Notices or contacting Suman Sir.',
      contextLines.length > 0 ? `\nACTIVE LEARNER CONTEXT:\n${contextLines.join('\n')}` : '',
      webContext.snippets.length > 0
        ? `\nLIVE WEB SEARCH RESULTS (${todayStr}):\n${webContext.snippets.map((s, idx) => `${idx + 1}. ${s}`).join('\n')}`
        : '',
    ]
      .filter(Boolean)
      .join('\n');

    const safeHistory = rawHistory
      .filter((h) => h && typeof h.text === 'string' && h.text.trim())
      .slice(-10)
      .map((h) => ({
        role: (h.role === 'model' ? 'model' : 'user') as 'user' | 'model',
        text: h.text.trim().slice(0, 2000),
      }));

    try {
      const { text: replyText, provider, model, usedNativeSearch, citations } = await generateWithUniversalAi(
        aiConfig,
        {
          systemInstruction,
          history: safeHistory,
          userPrompt: message.slice(0, 4000),
          tryGoogleSearch: shouldRunLiveWebSearch(message),
        }
      );

      const reply = replyText.trim();
      if (!reply) {
        res.status(502).json({ error: 'Venus AI returned an empty response. Please try again.' });
        return;
      }

      const seenUris = new Set<string>();
      const sources: WebSearchSource[] = [];
      for (const c of citations) {
        if (c.uri && !seenUris.has(c.uri)) {
          seenUris.add(c.uri);
          sources.push(c);
          if (sources.length >= 5) break;
        }
      }
      for (const webSrc of webContext.sources) {
        if (sources.length >= 5) break;
        if (!seenUris.has(webSrc.uri)) {
          seenUris.add(webSrc.uri);
          sources.push(webSrc);
        }
      }

      const searchUsed = usedNativeSearch || sources.length > 0;
      res.json({ reply, provider, model, sources, searchUsed });
    } catch (err: any) {
      const status = getErrStatus(err);
      if (status === 429) {
        console.warn('Venus AI Assistant temporarily rate-limited (429).');
        if (webContext.snippets.length > 0) {
          const hasBengali = /[\u0980-\u09FF]/.test(message);
          const fallbackLines = webContext.snippets.slice(0, 4).map((s) => `• ${s}`);
          const fallbackReply = hasBengali
            ? `এখন AI সার্ভারে সাময়িক কোটা সীমা পূর্ণ থাকায় লাইভ ওয়েব সার্চ থেকে পাওয়া সাম্প্রতিক তথ্য নিচে দেওয়া হলো (কয়েক মুহূর্ত পর আবার জিজ্ঞাসা করলে সম্পূর্ণ AI বিশ্লেষণ পাবেন):\n\n${fallbackLines.join('\n')}`
            : `Live AI quota is momentarily busy, so here are the latest live web search headlines for your query (please try again in a few moments for a full AI summary):\n\n${fallbackLines.join('\n')}`;
          res.json({
            reply: fallbackReply,
            model: 'live-web-fallback',
            sources: webContext.sources,
            searchUsed: true,
          });
          return;
        }
        res.status(429).json({
          error:
            'Venus AI এখন প্রচুর রিকোয়েস্টের কারণে সাময়িকভাবে ব্যস্ত (Rate Limit)। দয়া করে কিছুক্ষণ পর আবার চেষ্টা করুন।',
        });
        return;
      }

      console.warn('Venus AI Assistant warning:', String(err?.message || err));
      res.status(status >= 400 && status < 600 ? status : 500).json({
        error: 'Unable to reach Venus AI service right now. Please try again shortly.',
      });
    }
  });

  // --- ADMIN AI QUESTION GENERATOR (Universal Multi-Provider) ---
  app.post('/api/ai/generate-questions', async (req, res) => {
    const aiConfig = extractAiConfigFromHeadersAndBody(
      (name) => {
        const val = req.headers[name];
        return Array.isArray(val) ? val[0] : val;
      },
      req.body
    );
    const { candidates, error: keyError } = resolveAiCandidates(aiConfig);
    if (candidates.length === 0) {
      res.status(503).json({ error: keyError || 'AI service unavailable' });
      return;
    }

    const subject = String(req.body?.subject || '').trim();
    const chapter = String(req.body?.chapter || '').trim();
    const difficultyRaw = String(req.body?.difficulty || 'Medium').trim();
    const language = String(req.body?.language || 'Auto').trim();
    const examName = String(req.body?.examName || '').trim();
    const course = String(req.body?.course || '').trim();
    const questionCount = Math.max(1, Math.min(100, Number(req.body?.questionCount) || 5));
    const marksPerQuestion = Math.max(0.5, Math.min(20, Number(req.body?.marksPerQuestion) || 1));
    const negativeMarks = Math.max(0, Math.min(10, Number(req.body?.negativeMarks) || 0));

    if (!subject || !chapter) {
      res.status(400).json({ error: 'Subject and Chapter are required to generate questions.' });
      return;
    }

    const normalizedDifficulty = ['Easy', 'Medium', 'Hard', 'Mixed'].includes(difficultyRaw)
      ? difficultyRaw
      : 'Medium';

    const langLower = language.toLowerCase();
    const languageDirective =
      langLower.includes('bilingual')
        ? 'STRICT BILINGUAL REQUIREMENT (Bengali + English): Write EVERY questionText, ALL 4 options (optionA, optionB, optionC, optionD), AND the explanation in clear Bilingual format (Bengali বাংলা + English). Format questionText clearly with Bengali first and English translation (e.g. "বাংলা প্রশ্ন...\\n(English question...)"). For options, provide both Bengali and English where text-based (keep pure numbers/dates concise). For "explanation", ALWAYS include BOTH Bengali and English explanations clearly on separate lines: "বাংলা: <সঠিক উত্তর ও শর্টকাট সূত্রের সংক্ষিপ্ত ব্যাখ্যা>\\nEnglish: <concise 1-2 sentence explanation clarifying the correct answer or shortcut formula>".'
        : langLower.includes('bengali') || langLower.includes('বাংলা')
        ? 'Write ALL questions, options (A, B, C, D), and explanations in clean standard Bengali (বাংলা).'
        : langLower.includes('english')
        ? 'Write ALL questions, options (A, B, C, D), and explanations in clear exam-standard English.'
        : langLower.includes('hindi') || langLower.includes('हिन्दी')
        ? 'Write ALL questions, options (A, B, C, D), and explanations in clean standard Hindi (हिन्दी).'
        : 'Match the language/script used in the Subject/Chapter prompt naturally (if written in Bengali script, generate questions, options, and explanations in Bengali; if English, generate in English).';

    const difficultyDirective =
      normalizedDifficulty === 'Mixed'
        ? 'Include a balanced mix of Easy, Medium, and Hard competitive exam questions, and label each question\'s exact difficulty ("Easy", "Medium", or "Hard").'
        : `Set EVERY question to "${normalizedDifficulty}" competitive difficulty level.`;

    const todayStr = new Date().toISOString().split('T')[0];
    const topicNeedsWebCheck = /gk|affairs|polity|minister|president|governor|appointment|award|sport|election|current|wb|west bengal|india/i.test(
      `${subject} ${chapter}`
    );
    const webContext = topicNeedsWebCheck
      ? await fetchLiveWebContext(`${subject} ${chapter}`)
      : { snippets: [], sources: [] };

    const questionSchema = {
      type: 'object',
      properties: {
        questions: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              questionText: { type: 'string' },
              optionA: { type: 'string' },
              optionB: { type: 'string' },
              optionC: { type: 'string' },
              optionD: { type: 'string' },
              correctAnswer: { type: 'string', enum: ['A', 'B', 'C', 'D'] },
              difficulty: { type: 'string', enum: ['Easy', 'Medium', 'Hard'] },
              explanation: { type: 'string' },
            },
            required: ['questionText', 'optionA', 'optionB', 'optionC', 'optionD', 'correctAnswer', 'difficulty', 'explanation'],
          },
        },
      },
      required: ['questions'],
    };

    const chunkSize = 15;
    const allGenerated: any[] = [];
    let usedModel = '';
    let usedProvider = '';

    try {
      let remaining = questionCount;
      while (remaining > 0) {
        const batchCount = Math.min(chunkSize, remaining);
        remaining -= batchCount;

        const prompt = [
          `Generate exactly ${batchCount} high-accuracy, original multiple-choice exam questions for an Indian competitive exam coaching academy (Venus Competitive Alma Mater).`,
          `Current Date: ${todayStr}. If this topic involves current affairs or recent events, verify up-to-date facts as of ${todayStr}.`,
          `Subject: ${subject}`,
          `Chapter / Topic: ${chapter}`,
          examName ? `Target Exam: ${examName}` : '',
          course ? `Target Batch/Course: ${course}` : '',
          `Difficulty: ${normalizedDifficulty}. ${difficultyDirective}`,
          `Marks per question: ${marksPerQuestion} (Negative marking: -${negativeMarks})`,
          languageDirective,
          webContext.snippets.length > 0
            ? `\nVerified Live Reference Notes (${todayStr}):\n${webContext.snippets.map((s, i) => `${i + 1}. ${s}`).join('\n')}`
            : '',
          'Requirements:',
          '- Every question must have exactly 4 distinct options (optionA, optionB, optionC, optionD) and one unambiguously correct answer ("A", "B", "C", or "D").',
          '- Avoid repeating questions or trivial "All of the above" fillers unless pedagogically appropriate.',
          allGenerated.length > 0
            ? `- Do NOT repeat any of these previously generated topics/stems: ${allGenerated.slice(-10).map((q) => String(q.questionText || '').slice(0, 45)).join(' | ')}`
            : '',
          langLower.includes('bilingual')
            ? '- MANDATORY FOR EXPLANATION: Every question\'s "explanation" MUST be bilingual with BOTH a Bengali (বাংলা:) explanation line AND an English (English:) explanation line clarifying the right answer and shortcut formula.'
            : '- Include a concise 1-2 sentence explanation clarifying the right answer or shortcut formula.',
          'Return strictly valid JSON with exact format:',
          '{"questions":[{"questionText":"...","optionA":"...","optionB":"...","optionC":"...","optionD":"...","correctAnswer":"A","difficulty":"Medium","explanation":"..."}]}',
        ]
          .filter(Boolean)
          .join('\n');

        const { text: rawJsonText, provider, model } = await generateWithUniversalAi(aiConfig, {
          systemInstruction: 'You are an expert Indian competitive exam question paper setter. Always output strictly valid JSON matching the requested schema.',
          userPrompt: prompt,
          jsonSchema: questionSchema,
          expectJson: true,
          temperature: 0.3,
          maxTokens: 4096,
          tryGoogleSearch: false,
        });

        usedModel = model;
        usedProvider = provider;
        let parsed: { questions?: any[] } = {};
        try {
          parsed = JSON.parse(extractJsonText(rawJsonText)) as { questions?: any[] };
        } catch {
          throw new Error('AI returned an invalid JSON question batch. Please try again with fewer questions or retry.');
        }
        const rawList = Array.isArray(parsed.questions) ? parsed.questions : [];
        allGenerated.push(...rawList);
      }

      if (allGenerated.length === 0) {
        res.status(502).json({ error: 'AI returned no questions. Try refining the Chapter name.' });
        return;
      }

      const normalizedQuestions = allGenerated.slice(0, questionCount).map((item, idx) => {
        const rawAns = String(item?.correctAnswer || 'A').trim().toUpperCase();
        const correctAnswer = (['A', 'B', 'C', 'D'].includes(rawAns) ? rawAns : 'A') as
          | 'A'
          | 'B'
          | 'C'
          | 'D';
        const rawDiff = String(item?.difficulty || normalizedDifficulty);
        const difficulty = (
          ['Easy', 'Medium', 'Hard'].includes(rawDiff)
            ? rawDiff
            : normalizedDifficulty === 'Mixed'
            ? 'Medium'
            : normalizedDifficulty
        ) as 'Easy' | 'Medium' | 'Hard';

        return {
          tempId: `AIQ-${Date.now()}-${idx}`,
          questionText: String(item?.questionText || '').trim(),
          optionA: String(item?.optionA || '').trim(),
          optionB: String(item?.optionB || '').trim(),
          optionC: String(item?.optionC || '').trim(),
          optionD: String(item?.optionD || '').trim(),
          correctAnswer,
          marks: marksPerQuestion,
          negativeMarks,
          subject,
          chapter,
          difficulty,
          explanation: String(item?.explanation || '').trim(),
          aiGenerated: true,
        };
      });

      res.json({
        questions: normalizedQuestions,
        totalMarks: Number((normalizedQuestions.length * marksPerQuestion).toFixed(2)),
        provider: usedProvider,
        model: usedModel,
      });
    } catch (err: any) {
      const status = getErrStatus(err);
      if (status === 429) {
        console.warn('Admin AI Question Generator temporarily rate-limited (429).');
        res.status(429).json({
          error: 'AI কোটা সাময়িকভাবে পূর্ণ (Rate Limit)। দয়া করে কিছুক্ষণ পর আবার চেষ্টা করুন।',
        });
        return;
      }
      console.warn('Admin AI Question Generator warning:', String(err?.message || err));
      res.status(status >= 400 && status < 600 ? status : 500).json({
        error: err?.message || 'Failed to generate question paper with AI. Please retry.',
      });
    }
  });

  // REST Health & Live Room Discovery Endpoints
  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      uptimeSeconds: Math.floor(process.uptime()),
      activeRooms: rooms.size,
      serverTime: Date.now(),
    });
  });

  app.get('/api/live-classes/rooms', (_req, res) => {
    const summary = Array.from(rooms.values()).map((r) => ({
      roomId: r.roomId,
      title: r.title,
      subject: r.subject,
      categoryGroup: r.categoryGroup,
      hostName: r.hostName,
      status: r.status,
      startedAt: r.startedAt,
      participantCount: r.participants.size,
      hostConnected: Array.from(r.participants.values()).some((p) => p.role === 'host' && p.connected),
    }));
    res.json({ rooms: summary, serverTime: Date.now() });
  });

  app.get('/api/live-classes/rooms/:roomId', (req, res) => {
    const room = rooms.get(req.params.roomId);
    if (!room) {
      res.status(404).json({ error: 'Room not currently active', roomId: req.params.roomId });
      return;
    }
    res.json({ room: serializeRoom(room) });
  });

  const httpServer = http.createServer(app);
  // Keep HTTP server sockets open indefinitely for long-running 2h+ classrooms
  httpServer.keepAliveTimeout = 120000;
  httpServer.headersTimeout = 125000;
  httpServer.requestTimeout = 0;

  const wss = new WebSocketServer({
    noServer: true,
    maxPayload: 1024 * 1024,
  });

  httpServer.on('upgrade', (request, socket, head) => {
    const reqUrl = request.url || '/';
    let pathname = '/';
    try {
      pathname = new URL(reqUrl, `http://${request.headers.host || 'localhost'}`).pathname;
    } catch {
      pathname = reqUrl.split('?')[0] || '/';
    }

    if (pathname === '/ws/live-class') {
      wss.handleUpgrade(request, socket, head, (ws) => {
        wss.emit('connection', ws, request);
      });
    }
  });

  wss.on('connection', (rawWs: WebSocket) => {
    const ws = rawWs as ExtendedWebSocket;
    ws.isAlive = true;
    ws.peerId = null;
    ws.roomId = null;

    ws.on('pong', () => {
      ws.isAlive = true;
    });

    ws.on('message', (rawData) => {
      ws.isAlive = true;
      let msg: Record<string, any>;
      try {
        msg = JSON.parse(rawData.toString());
      } catch {
        return;
      }

      const type = String(msg.type || '');

      if (type === 'ping') {
        sendJson(ws, { type: 'pong', clientTime: msg.clientTime || Date.now(), serverTime: Date.now() });
        return;
      }

      if (type === 'join-room') {
        const roomId = String(msg.roomId || '').trim();
        const p = (msg.participant || {}) as Record<string, any>;
        const peerId = String(p.peerId || '').trim();
        if (!roomId || !peerId) return;

        // Clean up any previous room socket if user switched rooms
        if (ws.roomId && ws.peerId && (ws.roomId !== roomId || ws.peerId !== peerId)) {
          removePeerFromRoom(ws.roomId, ws.peerId, 'switched');
        }

        const key = socketKey(roomId, peerId);
        const pendingTimer = disconnectTimers.get(key);
        if (pendingTimer) {
          clearTimeout(pendingTimer);
          disconnectTimers.delete(key);
        }

        const prevSocket = peerSockets.get(key);
        if (prevSocket && prevSocket !== ws && prevSocket.readyState === WebSocket.OPEN) {
          try {
            prevSocket.close(1000, 'Replaced by newer connection');
          } catch {}
        }

        const room = getOrCreateRoom(roomId, msg.roomMeta);
        if (p.role === 'host' && room.status === 'ended') {
          room.status = 'live';
          room.endedAt = null;
        }

        const existingParticipant = room.participants.get(peerId);
        const participant: RoomParticipant = {
          peerId,
          studentId: String(p.studentId || existingParticipant?.studentId || peerId),
          name: String(p.name || existingParticipant?.name || 'Student').slice(0, 80),
          role: p.role === 'host' ? 'host' : 'student',
          avatarUrl: String(p.avatarUrl || existingParticipant?.avatarUrl || ''),
          course: String(p.course || existingParticipant?.course || ''),
          categoryGroup: String(p.categoryGroup || existingParticipant?.categoryGroup || room.categoryGroup),
          micMuted: room.muteAllActive && p.role !== 'host' ? true : Boolean(p.micMuted),
          videoOff: Boolean(p.videoOff),
          screenSharing: Boolean(p.screenSharing),
          handRaised: Boolean(existingParticipant?.handRaised && p.handRaised !== false ? existingParticipant.handRaised : p.handRaised),
          lowBandwidth: Boolean(p.lowBandwidth),
          joinedAt: existingParticipant?.joinedAt || Date.now(),
          lastSeen: Date.now(),
          connected: true,
        };

        room.participants.set(peerId, participant);
        if (participant.role === 'host' && !room.spotlightPeerId) {
          room.spotlightPeerId = participant.peerId;
        }
        room.lastActivityAt = Date.now();

        ws.roomId = roomId;
        ws.peerId = peerId;
        peerSockets.set(key, ws);

        // Send authoritative full snapshot to joining/reconnecting peer
        sendJson(ws, {
          type: 'room-state',
          room: serializeRoom(room),
          selfPeerId: peerId,
        });

        // Notify all existing peers so WebRTC peers can establish/renegotiate streams cleanly
        broadcastToRoom(
          roomId,
          {
            type: 'participant-joined',
            roomId,
            participant,
            reconnected: Boolean(existingParticipant),
            serverTime: Date.now(),
          },
          peerId
        );
        return;
      }

      // Subsequent actions require active joined room
      const roomId = String(msg.roomId || ws.roomId || '').trim();
      const peerId = String(ws.peerId || '').trim();
      if (!roomId || !peerId) return;

      const room = rooms.get(roomId);
      if (!room) return;
      const sender = room.participants.get(peerId);
      if (!sender) return;
      sender.lastSeen = Date.now();
      room.lastActivityAt = Date.now();

      if (type === 'leave-room') {
        ws.roomId = null;
        ws.peerId = null;
        removePeerFromRoom(roomId, peerId, 'left');
        return;
      }

      if (type === 'media-state') {
        if (typeof msg.micMuted === 'boolean') sender.micMuted = msg.micMuted;
        if (typeof msg.videoOff === 'boolean') sender.videoOff = msg.videoOff;
        if (typeof msg.screenSharing === 'boolean') sender.screenSharing = msg.screenSharing;
        if (typeof msg.lowBandwidth === 'boolean') sender.lowBandwidth = msg.lowBandwidth;
        broadcastToRoom(roomId, {
          type: 'participant-updated',
          roomId,
          participant: sender,
        });
        return;
      }

      if (type === 'raise-hand') {
        sender.handRaised = typeof msg.handRaised === 'boolean' ? msg.handRaised : !sender.handRaised;
        broadcastToRoom(roomId, {
          type: 'participant-updated',
          roomId,
          participant: sender,
        });
        return;
      }

      if (type === 'chat-message') {
        const cleanText = String(msg.text || '').trim().slice(0, 1000);
        if (!cleanText) return;
        const msgId = String(msg.messageId || `MSG-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`);
        if (room.messages.some((m) => m.id === msgId)) return; // Idempotency guard

        const chatItem: RoomChatMessage = {
          id: msgId,
          senderPeerId: peerId,
          senderName: sender.name,
          senderRole: sender.role,
          text: cleanText,
          timestamp: Date.now(),
        };
        room.messages.push(chatItem);
        if (room.messages.length > 200) {
          room.messages.splice(0, room.messages.length - 200);
        }
        broadcastToRoom(roomId, {
          type: 'chat-message',
          roomId,
          message: chatItem,
        });
        return;
      }

      if (type === 'webrtc-offer' || type === 'webrtc-answer' || type === 'webrtc-ice') {
        const toPeerId = String(msg.toPeerId || '').trim();
        if (!toPeerId) return;
        const targetSocket = peerSockets.get(socketKey(roomId, toPeerId));
        sendJson(targetSocket, {
          type,
          roomId,
          fromPeerId: peerId,
          toPeerId,
          payload: msg.payload,
        });
        return;
      }

      if (type === 'host-action' && sender.role === 'host') {
        const action = String(msg.action || '');
        const targetPeerId = String(msg.targetPeerId || '');

        if (action === 'mute-all') {
          room.muteAllActive = Boolean(msg.muteAll ?? true);
          for (const part of room.participants.values()) {
            if (part.role !== 'host') {
              part.micMuted = room.muteAllActive;
            }
          }
          broadcastToRoom(roomId, {
            type: 'host-moderation',
            roomId,
            action: 'mute-all',
            muteAllActive: room.muteAllActive,
            participants: Array.from(room.participants.values()),
          });
        } else if (action === 'mute-peer' && targetPeerId) {
          const target = room.participants.get(targetPeerId);
          if (target) {
            target.micMuted = true;
            broadcastToRoom(roomId, {
              type: 'participant-updated',
              roomId,
              participant: target,
            });
            const tSock = peerSockets.get(socketKey(roomId, targetPeerId));
            sendJson(tSock, { type: 'force-mute', roomId });
          }
        } else if (action === 'lower-hand' && targetPeerId) {
          const target = room.participants.get(targetPeerId);
          if (target) {
            target.handRaised = false;
            broadcastToRoom(roomId, {
              type: 'participant-updated',
              roomId,
              participant: target,
            });
          }
        } else if (action === 'spotlight-peer') {
          room.spotlightPeerId = targetPeerId || null;
          broadcastToRoom(roomId, {
            type: 'spotlight-changed',
            roomId,
            spotlightPeerId: room.spotlightPeerId,
          });
        } else if (action === 'remove-peer' && targetPeerId && targetPeerId !== peerId) {
          const tSock = peerSockets.get(socketKey(roomId, targetPeerId));
          sendJson(tSock, { type: 'removed-from-class', roomId });
          removePeerFromRoom(roomId, targetPeerId, 'removed');
        }
        return;
      }

      if (type === 'end-class' && sender.role === 'host') {
        room.status = 'ended';
        room.endedAt = Date.now();
        broadcastToRoom(roomId, {
          type: 'class-ended',
          roomId,
          endedBy: sender.name,
          endedAt: room.endedAt,
        });
      }
    });

    ws.on('close', () => {
      const roomId = ws.roomId;
      const peerId = ws.peerId;
      if (!roomId || !peerId) return;

      const key = socketKey(roomId, peerId);
      // Only handle if this socket is still the active socket for that peer
      if (peerSockets.get(key) !== ws) return;

      const room = rooms.get(roomId);
      const participant = room?.participants.get(peerId);
      if (participant) {
        participant.connected = false;
        participant.lastSeen = Date.now();
        broadcastToRoom(
          roomId,
          {
            type: 'participant-updated',
            roomId,
            participant,
          },
          peerId
        );
      }

      // Grace timer gives student/host 30 seconds to auto-reconnect without losing seat or chat state
      const existingTimer = disconnectTimers.get(key);
      if (existingTimer) clearTimeout(existingTimer);

      const timer = setTimeout(() => {
        disconnectTimers.delete(key);
        const currentSock = peerSockets.get(key);
        if (!currentSock || currentSock === ws) {
          removePeerFromRoom(roomId, peerId, 'timeout');
        }
      }, DISCONNECT_GRACE_MS);

      disconnectTimers.set(key, timer);
    });
  });

  // 15s WebSocket heartbeat prevents reverse proxy idle disconnects during 2-hour+ lectures
  const heartbeatInterval = setInterval(() => {
    const now = Date.now();
    wss.clients.forEach((client) => {
      const ext = client as ExtendedWebSocket;
      if (ext.isAlive === false) {
        try {
          ext.terminate();
        } catch {}
        return;
      }
      ext.isAlive = false;
      try {
        ext.ping();
      } catch {}
    });

    // Clean up ended rooms after retention period
    for (const [id, room] of rooms.entries()) {
      if (
        room.status === 'ended' &&
        room.participants.size === 0 &&
        now - room.lastActivityAt > ENDED_ROOM_RETENTION_MS
      ) {
        rooms.delete(id);
      }
    }
  }, HEARTBEAT_INTERVAL_MS);

  wss.on('close', () => {
    clearInterval(heartbeatInterval);
  });

  // Mount Vite middleware in development or serve built dist static files in production
  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`VCAM Classroom & Web Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
