import { GoogleGenAI } from '@google/genai';

export type AiProviderId =
  | 'auto'
  | 'gemini'
  | 'openai'
  | 'groq'
  | 'openrouter'
  | 'anthropic'
  | 'deepseek'
  | 'xai'
  | 'mistral'
  | 'together'
  | 'fireworks'
  | 'perplexity'
  | 'cerebras'
  | 'huggingface'
  | 'custom';

export interface AiClientConfig {
  provider?: string;
  apiKey?: string;
  model?: string;
  baseUrl?: string;
}

export interface WebSearchSource {
  title: string;
  uri: string;
}

export interface UniversalAiResult {
  text: string;
  provider: Exclude<AiProviderId, 'auto'>;
  model: string;
  usedNativeSearch: boolean;
  citations: WebSearchSource[];
}

export interface UniversalAiRequest {
  systemInstruction?: string;
  userPrompt: string;
  history?: Array<{ role: 'user' | 'model'; text: string }>;
  jsonSchema?: Record<string, unknown>;
  expectJson?: boolean;
  temperature?: number;
  maxTokens?: number;
  tryGoogleSearch?: boolean;
}

interface ProviderPreset {
  id: Exclude<AiProviderId, 'auto' | 'gemini' | 'custom'>;
  label: string;
  baseUrl: string;
  models: string[];
}

const GEMINI_MODELS = ['gemini-helium', 'gemini-3.5-flash-lite'];
const ANTHROPIC_MODELS = ['claude-sonnet-4-20250514', 'claude-3-5-haiku-20241022', 'claude-3-5-sonnet-20241022'];

const OPENAI_COMPAT_PRESETS: Record<
  Exclude<AiProviderId, 'auto' | 'gemini' | 'anthropic' | 'custom'>,
  ProviderPreset
> = {
  openai: {
    id: 'openai',
    label: 'OpenAI',
    baseUrl: 'https://api.openai.com/v1',
    models: ['gpt-4o-mini', 'gpt-4.1-mini', 'gpt-4o'],
  },
  groq: {
    id: 'groq',
    label: 'Groq',
    baseUrl: 'https://api.groq.com/openai/v1',
    models: ['llama-3.3-70b-versatile', 'llama-3.1-8b-instant', 'mixtral-8x7b-32768'],
  },
  openrouter: {
    id: 'openrouter',
    label: 'OpenRouter',
    baseUrl: 'https://openrouter.ai/api/v1',
    models: ['google/gemini-2.5-flash', 'openai/gpt-4o-mini', 'meta-llama/llama-3.3-70b-instruct:free'],
  },
  deepseek: {
    id: 'deepseek',
    label: 'DeepSeek',
    baseUrl: 'https://api.deepseek.com/v1',
    models: ['deepseek-chat', 'deepseek-reasoner'],
  },
  xai: {
    id: 'xai',
    label: 'xAI Grok',
    baseUrl: 'https://api.x.ai/v1',
    models: ['grok-2-latest', 'grok-beta'],
  },
  mistral: {
    id: 'mistral',
    label: 'Mistral AI',
    baseUrl: 'https://api.mistral.ai/v1',
    models: ['mistral-small-latest', 'mistral-medium-latest'],
  },
  together: {
    id: 'together',
    label: 'Together AI',
    baseUrl: 'https://api.together.xyz/v1',
    models: ['meta-llama/Llama-3.3-70B-Instruct-Turbo', 'Qwen/Qwen2.5-72B-Instruct-Turbo'],
  },
  fireworks: {
    id: 'fireworks',
    label: 'Fireworks AI',
    baseUrl: 'https://api.fireworks.ai/inference/v1',
    models: ['accounts/fireworks/models/llama-v3p3-70b-instruct', 'accounts/fireworks/models/qwen2p5-72b-instruct'],
  },
  perplexity: {
    id: 'perplexity',
    label: 'Perplexity',
    baseUrl: 'https://api.perplexity.ai',
    models: ['sonar', 'sonar-pro'],
  },
  cerebras: {
    id: 'cerebras',
    label: 'Cerebras',
    baseUrl: 'https://api.cerebras.ai/v1',
    models: ['llama-3.3-70b', 'llama3.1-8b'],
  },
  huggingface: {
    id: 'huggingface',
    label: 'Hugging Face',
    baseUrl: 'https://router.huggingface.co/v1',
    models: ['meta-llama/Llama-3.3-70B-Instruct', 'Qwen/Qwen2.5-72B-Instruct'],
  },
};

const VALID_PROVIDERS = new Set<string>([
  'auto',
  'gemini',
  'openai',
  'groq',
  'openrouter',
  'anthropic',
  'deepseek',
  'xai',
  'mistral',
  'together',
  'fireworks',
  'perplexity',
  'cerebras',
  'huggingface',
  'custom',
]);

let groundingDisabledUntil = 0;

export function getAiErrStatus(err: unknown): number {
  const anyErr = err as { status?: number; code?: number; message?: string };
  const code = Number(anyErr?.status || anyErr?.code || 0);
  if (code >= 400 && code < 600) return code;
  const msg = String(anyErr?.message || '');
  if (/401|UNAUTHENTICATED|invalid.{0,15}key|api key not valid/i.test(msg)) return 401;
  if (/403|PERMISSION_DENIED|forbidden/i.test(msg)) return 403;
  if (/429|RESOURCE_EXHAUSTED|quota|rate[- ]limit|too many requests/i.test(msg)) return 429;
  if (/503|UNAVAILABLE|overloaded|high demand/i.test(msg)) return 503;
  if (/400|INVALID_ARGUMENT/i.test(msg)) return 400;
  if (/404|NOT_FOUND/i.test(msg)) return 404;
  return 500;
}

export function extractJsonText(raw: string): string {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return '{}';
  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenceMatch ? fenceMatch[1].trim() : trimmed;
  const firstBrace = candidate.indexOf('{');
  const lastBrace = candidate.lastIndexOf('}');
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    return candidate.slice(firstBrace, lastBrace + 1);
  }
  return candidate;
}

function isPlaceholderKey(key: string): boolean {
  const k = key.trim();
  if (!k) return true;
  return /^(MY_GEMINI_API_KEY|YOUR_API_KEY|REPLACE_ME|sk-\.\.\.)$/i.test(k);
}

export function validateSafeBaseUrl(rawUrl: string): string | null {
  const trimmed = String(rawUrl || '').trim().replace(/\/+$/, '');
  if (!trimmed) return null;
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  if (parsed.protocol !== 'https:') {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  if (
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '0.0.0.0' ||
    host === '::1' ||
    host.endsWith('.local') ||
    host.endsWith('.internal') ||
    host === 'metadata.google.internal' ||
    /^10\./.test(host) ||
    /^192\.168\./.test(host) ||
    /^169\.254\./.test(host) ||
    /^172\.(1[6-9]|2\d|3[0-1])\./.test(host)
  ) {
    return null;
  }
  // Remove trailing /chat/completions if user pasted full endpoint URL
  const cleanedPath = parsed.pathname.replace(/\/chat\/completions\/?$/i, '').replace(/\/+$/, '');
  return `${parsed.origin}${cleanedPath}`;
}

export function detectProviderFromKey(apiKey: string, baseUrl?: string): Exclude<AiProviderId, 'auto'> {
  const key = apiKey.trim();
  if (baseUrl && validateSafeBaseUrl(baseUrl)) return 'custom';
  if (/^AIza/i.test(key)) return 'gemini';
  if (/^gsk_/i.test(key)) return 'groq';
  if (/^sk-or-/i.test(key)) return 'openrouter';
  if (/^sk-ant-/i.test(key)) return 'anthropic';
  if (/^pplx-/i.test(key)) return 'perplexity';
  if (/^xai-/i.test(key)) return 'xai';
  if (/^hf_/i.test(key)) return 'huggingface';
  if (/^csk-/i.test(key)) return 'cerebras';
  if (/^sk-proj-/i.test(key) || /^sk-svcacct-/i.test(key)) return 'openai';
  if (/^sk-/i.test(key)) return 'openai';
  return 'gemini';
}

interface ResolvedCandidate {
  provider: Exclude<AiProviderId, 'auto'>;
  apiKey: string;
  modelOverride?: string;
  baseUrl?: string;
  source: 'custom' | 'env';
}

export function resolveAiCandidates(reqConfig?: AiClientConfig): {
  candidates: ResolvedCandidate[];
  error?: string;
} {
  const candidates: ResolvedCandidate[] = [];
  const seen = new Set<string>();

  const pushCandidate = (cand: ResolvedCandidate) => {
    const dedupeKey = `${cand.provider}::${cand.apiKey}::${cand.baseUrl || ''}::${cand.modelOverride || ''}`;
    if (!seen.has(dedupeKey)) {
      seen.add(dedupeKey);
      candidates.push(cand);
    }
  };

  const userKey = String(reqConfig?.apiKey || '').trim();
  const userProviderRaw = String(reqConfig?.provider || 'auto').trim().toLowerCase();
  const userProvider: AiProviderId = VALID_PROVIDERS.has(userProviderRaw)
    ? (userProviderRaw as AiProviderId)
    : 'auto';
  const userModel = String(reqConfig?.model || '').trim() || undefined;
  const userBaseUrl = String(reqConfig?.baseUrl || '').trim();
  const safeCustomUrl = userBaseUrl ? validateSafeBaseUrl(userBaseUrl) : null;

  if (userBaseUrl && !safeCustomUrl && userProvider === 'custom') {
    return {
      candidates: [],
      error: 'Custom AI Base URL must be a valid public HTTPS URL (e.g. https://api.openai.com/v1).',
    };
  }

  if (!isPlaceholderKey(userKey)) {
    const detected =
      userProvider === 'auto'
        ? detectProviderFromKey(userKey, safeCustomUrl || undefined)
        : userProvider;

    pushCandidate({
      provider: detected,
      apiKey: userKey,
      modelOverride: userModel,
      baseUrl: safeCustomUrl || undefined,
      source: 'custom',
    });

    // Smart auto-fallback for generic `sk-...` keys (DeepSeek / OpenRouter / OpenAI share `sk-` prefix)
    if (userProvider === 'auto' && /^sk-/i.test(userKey) && !/^sk-proj-|^sk-ant-|^sk-or-/i.test(userKey)) {
      pushCandidate({
        provider: 'deepseek',
        apiKey: userKey,
        modelOverride: userModel,
        source: 'custom',
      });
      pushCandidate({
        provider: 'openrouter',
        apiKey: userKey,
        modelOverride: userModel,
        source: 'custom',
      });
    }
  }

  // Server Environment Variable Fallbacks (works automatically on Render / AI Studio / Netlify)
  const envSlots: Array<{ envName: string; provider: Exclude<AiProviderId, 'auto'>; baseUrl?: string; model?: string }> = [
    {
      envName: 'AI_API_KEY',
      provider:
        process.env.AI_PROVIDER && VALID_PROVIDERS.has(process.env.AI_PROVIDER.toLowerCase()) && process.env.AI_PROVIDER.toLowerCase() !== 'auto'
          ? (process.env.AI_PROVIDER.toLowerCase() as Exclude<AiProviderId, 'auto'>)
          : detectProviderFromKey(String(process.env.AI_API_KEY || ''), process.env.AI_BASE_URL),
      baseUrl: process.env.AI_BASE_URL ? validateSafeBaseUrl(process.env.AI_BASE_URL) || undefined : undefined,
      model: process.env.AI_MODEL || undefined,
    },
    { envName: 'GEMINI_API_KEY', provider: 'gemini' },
    { envName: 'OPENAI_API_KEY', provider: 'openai' },
    { envName: 'GROQ_API_KEY', provider: 'groq' },
    { envName: 'OPENROUTER_API_KEY', provider: 'openrouter' },
    { envName: 'ANTHROPIC_API_KEY', provider: 'anthropic' },
    { envName: 'DEEPSEEK_API_KEY', provider: 'deepseek' },
    { envName: 'XAI_API_KEY', provider: 'xai' },
    { envName: 'MISTRAL_API_KEY', provider: 'mistral' },
    { envName: 'PERPLEXITY_API_KEY', provider: 'perplexity' },
    { envName: 'TOGETHER_API_KEY', provider: 'together' },
    { envName: 'FIREWORKS_API_KEY', provider: 'fireworks' },
    { envName: 'CEREBRAS_API_KEY', provider: 'cerebras' },
    { envName: 'HF_API_KEY', provider: 'huggingface' },
  ];

  for (const slot of envSlots) {
    const val = String(process.env[slot.envName] || '').trim();
    if (!isPlaceholderKey(val)) {
      pushCandidate({
        provider: slot.provider,
        apiKey: val,
        modelOverride: slot.model,
        baseUrl: slot.baseUrl,
        source: 'env',
      });
    }
  }

  if (candidates.length === 0) {
    return {
      candidates: [],
      error:
        'No AI API Key configured. Please add any supported AI API Key (Gemini, OpenAI, Groq, OpenRouter, Claude, DeepSeek, etc.) in Admin Settings -> Venus AI tab.',
    };
  }

  return { candidates };
}

async function runGemini(cand: ResolvedCandidate, req: UniversalAiRequest): Promise<UniversalAiResult> {
  const ai = new GoogleGenAI({
    apiKey: cand.apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });

  const historyText = (req.history || [])
    .filter((h) => h && typeof h.text === 'string' && h.text.trim())
    .slice(-10)
    .map((h) => `${h.role === 'model' ? 'Assistant' : 'Student'}: ${h.text.trim().slice(0, 2000)}`)
    .join('\n\n');

  const inputPrompt = historyText
    ? `Previous conversation:\n${historyText}\n\nLatest Student Question:\n${req.userPrompt.slice(0, 4000)}`
    : req.userPrompt;

  const modelList = cand.modelOverride
    ? [cand.modelOverride, ...GEMINI_MODELS.filter((m) => m !== cand.modelOverride)]
    : GEMINI_MODELS;

  const attempts: Array<{ model: string; useSearch: boolean }> = [];
  for (const model of modelList) {
    if (req.tryGoogleSearch && !req.jsonSchema && !req.expectJson && Date.now() > groundingDisabledUntil) {
      attempts.push({ model, useSearch: true });
    }
    attempts.push({ model, useSearch: false });
  }

  let lastErr: unknown;
  for (const attempt of attempts) {
    try {
      const payload: Record<string, unknown> = {
        model: attempt.model,
        input: inputPrompt,
        store: false,
        generation_config: {
          thinking_level: attempt.model === 'gemini-3.5-flash-lite' ? 'minimal' : 'low',
        },
      };
      if (req.systemInstruction) {
        payload.system_instruction = req.systemInstruction;
      }
      if (req.jsonSchema) {
        payload.response_format = {
          type: 'text',
          mime_type: 'application/json',
          schema: req.jsonSchema,
        };
      } else if (req.expectJson) {
        payload.response_format = {
          type: 'text',
          mime_type: 'application/json',
        };
      }
      if (attempt.useSearch) {
        payload.tools = [{ type: 'google_search' }];
      }

      const interaction = await ai.interactions.create(payload as any);
      const text = String(interaction?.output_text || '').trim();
      const citations: WebSearchSource[] = [];

      if (Array.isArray(interaction?.steps)) {
        for (const step of interaction.steps as any[]) {
          if (step?.type === 'model_output' && Array.isArray(step?.content)) {
            for (const block of step.content) {
              if (Array.isArray(block?.annotations)) {
                for (const ann of block.annotations) {
                  if (ann?.type === 'url_citation' && ann?.url) {
                    citations.push({
                      title: String(ann.title || ann.url.replace(/^https?:\/\/(www\.)?/i, '').split('/')[0]),
                      uri: String(ann.url),
                    });
                  }
                }
              }
            }
          }
        }
      }

      if (!text) {
        throw new Error(`Empty response from ${attempt.model}`);
      }

      return {
        text,
        provider: 'gemini',
        model: attempt.model,
        usedNativeSearch: attempt.useSearch,
        citations,
      };
    } catch (err) {
      lastErr = err;
      const status = getAiErrStatus(err);
      if (attempt.useSearch && (status === 429 || status === 400 || status === 403 || status === 404)) {
        groundingDisabledUntil = Date.now() + 10 * 60 * 1000;
        continue;
      }
      // On invalid key (401), abort trying more Gemini models with the same key
      if (status === 401) break;
    }
  }

  throw lastErr || new Error('Gemini API request failed.');
}

async function runAnthropic(cand: ResolvedCandidate, req: UniversalAiRequest): Promise<UniversalAiResult> {
  const models = cand.modelOverride
    ? [cand.modelOverride, ...ANTHROPIC_MODELS.filter((m) => m !== cand.modelOverride)]
    : ANTHROPIC_MODELS;

  const messages: Array<{ role: 'user' | 'assistant'; content: string }> = [];
  for (const h of (req.history || []).slice(-10)) {
    if (h && typeof h.text === 'string' && h.text.trim()) {
      messages.push({
        role: h.role === 'model' ? 'assistant' : 'user',
        content: h.text.trim().slice(0, 2000),
      });
    }
  }
  messages.push({ role: 'user', content: req.userPrompt });

  const systemText = [
    req.systemInstruction || '',
    req.expectJson || req.jsonSchema
      ? 'Output ONLY strictly valid raw JSON with no markdown fences, preamble, or trailing text.'
      : '',
  ]
    .filter(Boolean)
    .join('\n\n');

  let lastErr: unknown;
  for (const model of models) {
    try {
      const res = await fetch('https://api.anthropic.com/v1/messages', {
        method: 'POST',
        signal: AbortSignal.timeout(45000),
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': cand.apiKey,
          'anthropic-version': '2023-06-01',
        },
        body: JSON.stringify({
          model,
          max_tokens: req.maxTokens || (req.expectJson || req.jsonSchema ? 4096 : 1536),
          temperature: req.temperature ?? (req.expectJson || req.jsonSchema ? 0.3 : 0.6),
          ...(systemText ? { system: systemText } : {}),
          messages,
        }),
      });

      const data = (await res.json().catch(() => ({}))) as any;
      if (!res.ok) {
        const err = new Error(
          String(data?.error?.message || `Anthropic HTTP ${res.status}`)
        ) as Error & { status?: number };
        err.status = res.status;
        throw err;
      }

      const contentBlocks = Array.isArray(data?.content) ? data.content : [];
      const text = contentBlocks
        .filter((b: any) => b?.type === 'text' && typeof b?.text === 'string')
        .map((b: any) => b.text)
        .join('')
        .trim();

      if (!text) {
        throw new Error(`Empty response from Anthropic (${model})`);
      }

      return {
        text,
        provider: 'anthropic',
        model,
        usedNativeSearch: false,
        citations: [],
      };
    } catch (err) {
      lastErr = err;
      if (getAiErrStatus(err) === 401) break;
    }
  }

  throw lastErr || new Error('Anthropic API request failed.');
}

async function runOpenAiCompatible(cand: ResolvedCandidate, req: UniversalAiRequest): Promise<UniversalAiResult> {
  const preset =
    cand.provider !== 'gemini' && cand.provider !== 'anthropic' && cand.provider !== 'custom'
      ? OPENAI_COMPAT_PRESETS[cand.provider]
      : undefined;

  const baseUrl = cand.baseUrl ? validateSafeBaseUrl(cand.baseUrl) : preset?.baseUrl || null;
  if (!baseUrl) {
    const err = new Error(
      'Custom AI provider requires a valid HTTPS Base URL (e.g. https://api.openai.com/v1).'
    ) as Error & { status?: number };
    err.status = 400;
    throw err;
  }

  const defaultModels = preset ? preset.models : ['gpt-4o-mini'];
  const models = cand.modelOverride
    ? [cand.modelOverride, ...defaultModels.filter((m) => m !== cand.modelOverride)]
    : defaultModels;

  const messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [];
  const systemText = [
    req.systemInstruction || '',
    req.expectJson || req.jsonSchema
      ? 'Output ONLY strictly valid raw JSON matching the requested structure. Do not include markdown code fences or extra commentary.'
      : '',
  ]
    .filter(Boolean)
    .join('\n\n');
  if (systemText) {
    messages.push({ role: 'system', content: systemText });
  }
  for (const h of (req.history || []).slice(-10)) {
    if (h && typeof h.text === 'string' && h.text.trim()) {
      messages.push({
        role: h.role === 'model' ? 'assistant' : 'user',
        content: h.text.trim().slice(0, 2000),
      });
    }
  }
  messages.push({ role: 'user', content: req.userPrompt });

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${cand.apiKey}`,
  };
  if (cand.provider === 'openrouter') {
    headers['HTTP-Referer'] = 'https://vcam.site';
    headers['X-Title'] = 'Venus Competitive Alma Mater';
  }

  let lastErr: unknown;
  for (const model of models) {
    // Try with json_object response_format first when expecting JSON; retry cleanly without if provider rejects it
    const formatAttempts = req.expectJson || req.jsonSchema ? [true, false] : [false];

    for (const useJsonMode of formatAttempts) {
      try {
        const body: Record<string, unknown> = {
          model,
          messages,
          temperature: req.temperature ?? (req.expectJson || req.jsonSchema ? 0.3 : 0.6),
          max_tokens: req.maxTokens || (req.expectJson || req.jsonSchema ? 4096 : 1536),
        };
        if (useJsonMode && cand.provider !== 'perplexity') {
          body.response_format = { type: 'json_object' };
        }

        const res = await fetch(`${baseUrl}/chat/completions`, {
          method: 'POST',
          signal: AbortSignal.timeout(45000),
          headers,
          body: JSON.stringify(body),
        });

        const data = (await res.json().catch(() => ({}))) as any;
        if (!res.ok) {
          const err = new Error(
            String(data?.error?.message || data?.message || `${preset?.label || cand.provider} HTTP ${res.status}`)
          ) as Error & { status?: number };
          err.status = res.status;
          throw err;
        }

        const rawContent = data?.choices?.[0]?.message?.content;
        const text =
          typeof rawContent === 'string'
            ? rawContent.trim()
            : Array.isArray(rawContent)
            ? rawContent
                .map((part: any) => (typeof part?.text === 'string' ? part.text : ''))
                .join('')
                .trim()
            : '';

        if (!text) {
          throw new Error(`Empty response from ${preset?.label || cand.provider} (${model})`);
        }

        const citations: WebSearchSource[] = [];
        if (Array.isArray(data?.citations)) {
          for (const url of data.citations) {
            if (typeof url === 'string' && url.startsWith('http')) {
              citations.push({
                title: url.replace(/^https?:\/\/(www\.)?/i, '').split('/')[0],
                uri: url,
              });
            }
          }
        }

        return {
          text,
          provider: cand.provider,
          model,
          usedNativeSearch: cand.provider === 'perplexity' && citations.length > 0,
          citations,
        };
      } catch (err) {
        lastErr = err;
        const status = getAiErrStatus(err);
        if (useJsonMode && status === 400) {
          continue; // Retry without response_format
        }
        if (status === 401) {
          throw err; // Invalid key for this provider — break to next candidate
        }
        break; // Move to next model
      }
    }
  }

  throw lastErr || new Error(`${preset?.label || cand.provider} API request failed.`);
}

export async function generateWithUniversalAi(
  reqConfig: AiClientConfig | undefined,
  req: UniversalAiRequest
): Promise<UniversalAiResult> {
  const { candidates, error } = resolveAiCandidates(reqConfig);
  if (candidates.length === 0) {
    const err = new Error(error || 'No AI API key configured.') as Error & { status?: number };
    err.status = 503;
    throw err;
  }

  let lastErr: unknown;
  for (const cand of candidates) {
    try {
      if (cand.provider === 'gemini') {
        return await runGemini(cand, req);
      }
      if (cand.provider === 'anthropic') {
        return await runAnthropic(cand, req);
      }
      return await runOpenAiCompatible(cand, req);
    } catch (err) {
      lastErr = err;
      // Continue trying fallback candidates (e.g., sk- DeepSeek/OpenRouter or env keys)
    }
  }

  throw lastErr || new Error('All configured AI providers failed to respond.');
}

export function extractAiConfigFromHeadersAndBody(
  getHeader: (name: string) => string | undefined,
  body: Record<string, any> | undefined
): AiClientConfig {
  const apiKey = String(
    getHeader('x-ai-api-key') ||
      body?.aiApiKey ||
      getHeader('x-gemini-api-key') ||
      body?.geminiApiKey ||
      ''
  ).trim();
  const provider = String(getHeader('x-ai-provider') || body?.aiProvider || 'auto').trim();
  const model = String(getHeader('x-ai-model') || body?.aiModel || '').trim();
  const baseUrl = String(getHeader('x-ai-base-url') || body?.aiBaseUrl || '').trim();

  return {
    apiKey: apiKey || undefined,
    provider: provider || 'auto',
    model: model || undefined,
    baseUrl: baseUrl || undefined,
  };
}
