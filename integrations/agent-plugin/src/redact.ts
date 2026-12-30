/**
 * Best-effort secret redaction before anything is sent to Honcho.
 * Formats it doesn't know pass through.
 */

const SECRET_NAME =
  '(?:PASSWORD|PASSWD|PWD|SECRET|TOKEN|API[_-]?KEY|ACCESS[_-]?KEY|PRIVATE[_-]?KEY|CREDENTIALS?)'
// A quoted value, escaped quotes included
const QUOTED = `"(?:[^"\\\\\\n]|\\\\.)*"|'(?:[^'\\\\\\n]|\\\\.)*'`
const KEY = `([\\w-]*${SECRET_NAME}[\\w-]*)`

const RULES: Array<{ pattern: RegExp; replacement: string }> = [
  // PEM private keys, including one cut off before its END line
  {
    pattern:
      /-----BEGIN ([A-Z0-9 ]*)PRIVATE KEY-----[\s\S]*?(?:-----END \1PRIVATE KEY-----|$)/g,
    replacement: '[redacted private key]',
  },
  // KEY=value assignments with a secret-bearing key; a quoted value may span
  // lines (dotenv), and one that never closes runs to the end of the line
  {
    pattern: new RegExp(
      `\\b(\\w*${SECRET_NAME}\\w*)\\s*=\\s*("(?:[^"\\\\]|\\\\.)*"|'(?:[^'\\\\]|\\\\.)*'|["'][^\\n]*|[^\\s;|&"']+)`,
      'gi'
    ),
    replacement: '$1=[redacted]',
  },
  // key: value with a secret-bearing key at the start of a line (YAML,
  // headers): an unquoted value runs to the end of the line
  {
    pattern: new RegExp(
      `^([ \\t-]*)(["']?)${KEY}\\2([ \\t]*:[ \\t]*)(${QUOTED}|[^\\n]+)`,
      'gim'
    ),
    replacement: '$1$2$3$2$4[redacted]',
  },
  // ...or after a quote, brace or comma (JSON, curl -H "X-Api-Key: ..."): an
  // unquoted value runs to the next quote, comma, semicolon or brace
  {
    pattern: new RegExp(
      `(["'{,][ \\t]*)(["']?)${KEY}\\2([ \\t]*:[ \\t]*)(${QUOTED}|[^\\n,;}"']+)`,
      'gi'
    ),
    replacement: '$1$2$3$2$4[redacted]',
  },
  // --password / --token style CLI flags
  {
    pattern:
      /(--(?:password|passwd|pwd|token|api-?key|secret|auth)[= ])(?:"[^"]*"|'[^']*'|[^\s;|&"']+)/gi,
    replacement: '$1[redacted]',
  },
  // Authorization headers, then a Bearer token on its own
  {
    pattern: /(authorization:\s*(?:bearer|basic|token)\s+)[^\s"']+/gi,
    replacement: '$1[redacted]',
  },
  {
    pattern: /\b(bearer\s+)[A-Za-z0-9._~+/-]{12,}=*/gi,
    replacement: '$1[redacted]',
  },
  // Credentials embedded in URLs (scheme://user:pass@host)
  {
    pattern: /([a-z][a-z0-9+.-]*:\/\/[^/\s:@]+:)[^@\s]+@/gi,
    replacement: '$1[redacted]@',
  },
  // Well-known token shapes: Honcho, AWS, OpenAI/Anthropic sk-, Stripe,
  // Google, GitHub, Slack, GitLab, npm, JWTs
  {
    pattern:
      /\b(?:hch[_-]?[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{16,}|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{35}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{20,}|npm_[A-Za-z0-9]{36}|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})\b/g,
    replacement: '[redacted]',
  },
]

export function redactSecrets(text: string): string {
  let out = text
  for (const rule of RULES) out = out.replace(rule.pattern, rule.replacement)
  return out
}

/** Collapse fenced code blocks longer than `maxLines` so the deriver sees prose, not source. */
export function collapseCodeBlocks(text: string, maxLines = 12): string {
  return text.replace(/```[^\n]*\n([\s\S]*?)```/g, (block, body: string) => {
    const lines = body.split('\n').length
    return lines > maxLines ? `[code block omitted, ${lines} lines]` : block
  })
}
