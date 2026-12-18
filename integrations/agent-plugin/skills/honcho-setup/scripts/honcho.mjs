// src/cli.ts
import { spawn } from "node:child_process";
import {
  existsSync as existsSync3,
  mkdirSync as mkdirSync2,
  readFileSync as readFileSync3,
  unlinkSync as unlinkSync2,
  writeFileSync as writeFileSync2
} from "node:fs";
import { dirname as dirname2, join as join3 } from "node:path";

// node_modules/@honcho-ai/harness-plugin-core/dist/config.js
import { existsSync as existsSync2, readFileSync as readFileSync2 } from "node:fs";
import { homedir } from "node:os";
import { join as join2 } from "node:path";

// node_modules/@honcho-ai/harness-plugin-core/dist/legacy/v01.js
var isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
var str = (v) => typeof v === "string" && v ? v : undefined;
function v01Reader(file, host) {
  const hosts = isObj(file.hosts) ? file.hosts : {};
  const v1 = typeof file.schemaVersion === "number" && file.schemaVersion >= 1;
  const pick = (b) => {
    const o = isObj(b) ? b : {};
    if (v1)
      return { apiKey: isObj(o.auth) ? str(o.auth.apiKey) : undefined, peerName: str(o.peerName), workspace: str(o.workspace), baseUrl: str(o.baseUrl) };
    return {
      apiKey: (isObj(o.auth) ? str(o.auth.apiKey) : undefined) ?? str(o.apiKey),
      peerName: str(o.peerName),
      workspace: str(o.workspace) ?? str(o.workspaceId),
      baseUrl: str(o.baseUrl) ?? str(o.environmentUrl) ?? (isObj(o.endpoint) ? str(o.endpoint.baseUrl) : undefined)
    };
  };
  const own = pick(hosts[host]);
  const top = pick(file);
  return {
    apiKey: own.apiKey ?? top.apiKey,
    peerName: own.peerName ?? top.peerName,
    workspace: own.workspace ?? top.workspace,
    aiPeer: isObj(hosts[host]) ? str(hosts[host].aiPeer) : undefined,
    baseUrl: own.baseUrl ?? top.baseUrl
  };
}

// node_modules/@honcho-ai/harness-plugin-core/dist/oauth.js
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
var OAUTH_DEVICE_URL = "https://api.honcho.dev/oauth/device_authorization";
var OAUTH_TOKEN_URL = "https://api.honcho.dev/oauth/token";
var OAUTH_SCOPE = "write";
var DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code";
var SLOW_DOWN_STEP_S = 5;
var DEFAULT_DEVICE_EXPIRES_S = 600;
var REQUEST_TIMEOUT_MS = 1e4;
var REFRESH_SKEW_S = 60;
var LOCK_STALE_MS = REQUEST_TIMEOUT_MS + 5000;
var LOCK_WAIT_MS = LOCK_STALE_MS + 5000;
var PERMANENT_ERRORS = new Set(["invalid_grant", "invalid_client", "unauthorized_client"]);

class OAuthError extends Error {
  code;
  constructor(code, description) {
    super(description || code);
    this.code = code;
    this.name = "OAuthError";
  }
}
function isCloud(baseUrl) {
  return normalizeBaseUrl(baseUrl || DEFAULT_BASE_URL) === DEFAULT_BASE_URL;
}
function accessValid(t, skewS = REFRESH_SKEW_S, nowS = Date.now() / 1000) {
  return !!t?.accessToken && nowS < t.accessExpiresAt - skewS;
}
async function post(url, form, t) {
  const f = t?.fetch ?? fetch;
  let res;
  try {
    res = await f(url, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded", Accept: "application/json" },
      body: new URLSearchParams(form).toString(),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS)
    });
  } catch (e) {
    throw new OAuthError("connection_error", `could not reach ${url}: ${e.message}`);
  }
  let body = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  return { status: res.status, body };
}
function errorOf(r) {
  const b = r.body;
  if (b && typeof b === "object" && typeof b.error === "string")
    return new OAuthError(b.error, b.error_description);
  return new OAuthError("invalid_response");
}
function tokensFrom(body, clientId, prev) {
  if (!body || typeof body.access_token !== "string" || !Number.isFinite(Number(body.expires_in))) {
    throw new OAuthError("invalid_response", "malformed token response");
  }
  return {
    accessToken: body.access_token,
    refreshToken: body.refresh_token || prev?.refreshToken || "",
    accessExpiresAt: Math.floor(Date.now() / 1000) + Number(body.expires_in),
    clientId,
    scope: body.scope || prev?.scope || OAUTH_SCOPE
  };
}
async function requestDeviceCode(opts) {
  const r = await post(opts.deviceUrl ?? OAUTH_DEVICE_URL, { client_id: opts.clientId, scope: OAUTH_SCOPE, source: opts.source }, opts);
  if (r.status !== 200)
    throw errorOf(r);
  const b = r.body;
  if (!b?.device_code || !b?.user_code || !b?.verification_uri) {
    throw new OAuthError("invalid_response", "malformed device authorization response");
  }
  return {
    deviceCode: b.device_code,
    userCode: b.user_code,
    verificationUri: b.verification_uri,
    verificationUriComplete: b.verification_uri_complete || b.verification_uri,
    expiresIn: Number(b.expires_in) > 0 ? Number(b.expires_in) : DEFAULT_DEVICE_EXPIRES_S,
    interval: Number(b.interval) || 5
  };
}
async function pollForToken(device, opts) {
  const clientId = opts.clientId;
  const sleep = opts.sleep ?? ((ms) => new Promise((r) => setTimeout(r, ms)));
  const deadline = Date.now() + device.expiresIn * 1000;
  let interval = device.interval;
  while (true) {
    if (Date.now() >= deadline)
      throw new OAuthError("expired_token", "timed out waiting for approval");
    await sleep(interval * 1000);
    let r;
    try {
      r = await post(opts.tokenUrl ?? OAUTH_TOKEN_URL, { grant_type: DEVICE_GRANT_TYPE, device_code: device.deviceCode, client_id: clientId }, opts);
    } catch (e) {
      if (e instanceof OAuthError && e.code === "connection_error")
        continue;
      throw e;
    }
    if (r.status === 200)
      return tokensFrom(r.body, clientId);
    if (r.status >= 500)
      continue;
    const err = errorOf(r);
    if (err.code === "authorization_pending")
      continue;
    if (err.code === "slow_down") {
      interval += SLOW_DOWN_STEP_S;
      continue;
    }
    throw err;
  }
}
async function refreshAccessToken(prev, opts = {}) {
  const r = await post(opts.tokenUrl ?? OAUTH_TOKEN_URL, { grant_type: "refresh_token", refresh_token: prev.refreshToken, client_id: prev.clientId }, opts);
  if (r.status !== 200)
    throw errorOf(r);
  return tokensFrom(r.body, prev.clientId, prev);
}
function isObj2(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}
function asTokens(v) {
  if (!isObj2(v) || typeof v.accessToken !== "string" || !v.accessToken)
    return;
  return {
    accessToken: v.accessToken,
    refreshToken: typeof v.refreshToken === "string" ? v.refreshToken : "",
    accessExpiresAt: Number(v.accessExpiresAt) || 0,
    clientId: typeof v.clientId === "string" ? v.clientId : "",
    scope: typeof v.scope === "string" ? v.scope : ""
  };
}
function readFile(path) {
  if (!existsSync(path))
    return {};
  const parsed = JSON.parse(readFileSync(path, "utf-8"));
  return isObj2(parsed) ? parsed : {};
}
function readGrant(file, host, legacy) {
  return asTokens(effectiveBlock(file, host, legacy).oauth);
}
function holderAlive(token, ageMs) {
  if (token === "")
    return ageMs < 1000;
  const pid = Number(token.split(":")[0]);
  if (!Number.isInteger(pid) || pid <= 0)
    return true;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e.code === "EPERM";
  }
}
async function withConfigLock(path, fn) {
  const lock = `${path}.lock`;
  mkdirSync(dirname(path), { recursive: true });
  const start = Date.now();
  let fd;
  while (fd === undefined) {
    try {
      fd = openSync(lock, "wx", 384);
    } catch (e) {
      if (e.code !== "EEXIST")
        throw e;
      try {
        const age = Date.now() - statSync(lock).mtimeMs;
        if (age > LOCK_STALE_MS || !holderAlive(readFileSync(lock, "utf-8"), age))
          unlinkSync(lock);
      } catch {}
      if (Date.now() - start > LOCK_WAIT_MS)
        throw new Error(`timed out waiting for ${lock}`);
      await new Promise((r) => setTimeout(r, 50 + Math.random() * 50));
    }
  }
  const token = `${process.pid}:${Math.random().toString(36).slice(2)}`;
  try {
    writeFileSync(fd, token);
    return await fn();
  } finally {
    closeSync(fd);
    try {
      if (readFileSync(lock, "utf-8") === token)
        unlinkSync(lock);
    } catch {}
  }
}
function writeFileAtomic(path, data) {
  const tmp = join(dirname(path), `.${Date.now()}-${process.pid}-${Math.random().toString(36).slice(2)}.tmp`);
  writeFileSync(tmp, JSON.stringify(data, null, 2) + `
`, { mode: 384 });
  renameSync(tmp, path);
}
async function updateConfigFile(path, mutate) {
  await withConfigLock(path, async () => {
    const file = readFile(path);
    mutate(file);
    writeFileAtomic(path, file);
  });
}
function setGrant(file, host, tokens) {
  const block = hostBlock(file, host);
  if (tokens)
    block.oauth = tokens;
  else
    delete block.oauth;
}
async function saveGrant(path, host, tokens) {
  await updateConfigFile(path, (file) => {
    setGrant(file, host, tokens);
    if (tokens) {
      const block = hostBlock(file, host);
      delete block.apiKey;
      delete block.baseUrl;
    }
  });
}
function serverOf(block, baseUrl, env) {
  return baseUrl ?? (env.HONCHO_BASE_URL || undefined) ?? (typeof block.baseUrl === "string" && block.baseUrl ? block.baseUrl : undefined);
}
function pickCredential(file, opts) {
  const env = opts.env ?? process.env;
  if (env.HONCHO_API_KEY)
    return { token: env.HONCHO_API_KEY, source: "env" };
  const block = effectiveBlock(file, opts.host, opts.legacy);
  const g = isCloud(serverOf(block, opts.baseUrl, env)) ? asTokens(block.oauth) : undefined;
  if (g)
    return { token: g.accessToken, source: "oauth", expiresAt: g.accessExpiresAt, ...accessValid(g, 0) ? {} : { expired: true } };
  return typeof block.apiKey === "string" && block.apiKey ? { token: block.apiKey, source: "apiKey" } : null;
}
async function ensureFreshCredential(opts) {
  const env = opts.env ?? process.env;
  if (env.HONCHO_API_KEY)
    return { token: env.HONCHO_API_KEY, source: "env" };
  let file;
  try {
    file = readFile(opts.path);
  } catch {
    file = {};
  }
  const block = effectiveBlock(file, opts.host, opts.legacy);
  const g = isCloud(serverOf(block, opts.baseUrl, env)) ? asTokens(block.oauth) : undefined;
  if (!g || accessValid(g) || !g.refreshToken)
    return pickCredential(file, opts);
  let error;
  try {
    await withConfigLock(opts.path, async () => {
      const current = readGrant(readFile(opts.path), opts.host, opts.legacy);
      if (!current || accessValid(current))
        return;
      const next = await refreshAccessToken(current, opts);
      const latest = readFile(opts.path);
      setGrant(latest, opts.host, next);
      writeFileAtomic(opts.path, latest);
    });
  } catch (e) {
    error = e instanceof OAuthError ? e.code : e.message;
  }
  try {
    file = readFile(opts.path);
  } catch {}
  const cred = pickCredential(file, opts);
  if (cred && error) {
    cred.error = error;
    if (PERMANENT_ERRORS.has(error))
      cred.reauthRequired = true;
  }
  return cred;
}

// node_modules/@honcho-ai/harness-plugin-core/dist/config.js
var DEFAULT_BASE_URL = "https://api.honcho.dev";
var CONFIG_SCHEMA_VERSION = 2;
function isObj3(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}
function str2(v) {
  return typeof v === "string" && v ? v : undefined;
}
function normalizeBaseUrl(input) {
  let s = input.trim();
  if (!s)
    return s;
  if (!s.startsWith("http://") && !s.startsWith("https://")) {
    const host = s.split("/")[0].split(":")[0].toLowerCase();
    const local = host === "localhost" || host === "127.0.0.1" || host === "::1";
    s = `${local ? "http" : "https"}://${s}`;
  }
  try {
    const u = new URL(s);
    u.hostname = u.hostname.toLowerCase();
    const path = u.pathname === "/" ? "" : u.pathname.replace(/\/+$/, "");
    return `${u.protocol}//${u.host}${path}`;
  } catch {
    return s;
  }
}
function resolveConfig(file, opts) {
  const env = opts.env ?? process.env;
  const { host } = opts;
  const block = effectiveBlock(file, host, opts.legacy);
  return {
    host,
    peerName: str2(env.HONCHO_PEER_NAME) ?? str2(block.peerName) ?? str2(env.USER) ?? str2(env.USERNAME) ?? "user",
    workspace: str2(env.HONCHO_WORKSPACE) ?? str2(block.workspace) ?? opts.defaults?.workspace ?? host,
    aiPeer: str2(env.HONCHO_AI_PEER) ?? str2(block.aiPeer) ?? opts.defaults?.aiPeer ?? host,
    baseUrl: normalizeBaseUrl(str2(env.HONCHO_BASE_URL) ?? str2(block.baseUrl) ?? DEFAULT_BASE_URL),
    warnings: checkConfig(file).map((i) => i.message)
  };
}
function configPath(env = process.env) {
  if (env.HONCHO_CONFIG_PATH)
    return env.HONCHO_CONFIG_PATH;
  const home = env.HOME || env.USERPROFILE || homedir();
  return join2(home, ".honcho", "config.json");
}
function readConfigFile(env = process.env) {
  const path = configPath(env);
  if (!existsSync2(path))
    return {};
  try {
    const parsed = JSON.parse(readFileSync2(path, "utf-8"));
    return isObj3(parsed) ? parsed : {};
  } catch {
    return {};
  }
}
function loadConfig(opts) {
  return resolveConfig(readConfigFile(opts.env), opts);
}
async function saveHost(path, host, patch, legacy) {
  await updateConfigFile(path, (file) => {
    if (isNewer(file))
      throw new Error(`${path} was written by a newer Honcho plugin; update this one.`);
    const block = writeBlock(file, host, hostMigration(file, host, [], legacy));
    if ("baseUrl" in patch && !("apiKey" in patch) && !sameServer(patch.baseUrl, str2(block.baseUrl)))
      delete block.apiKey;
    for (const [k, v] of Object.entries(patch)) {
      if (v === undefined)
        delete block[k];
      else
        block[k] = v;
    }
    block.schemaVersion = CONFIG_SCHEMA_VERSION;
  });
}
var MOVABLE = ["apiKey", "peerName", "workspace", "aiPeer", "baseUrl"];
function isNewer(file) {
  return isObj3(file) && typeof file.schemaVersion === "number" && file.schemaVersion > CONFIG_SCHEMA_VERSION;
}
function isMigrated(block) {
  return isObj3(block) && typeof block.schemaVersion === "number" && block.schemaVersion >= CONFIG_SCHEMA_VERSION;
}
function sameServer(a, b) {
  return normalizeBaseUrl(a ?? DEFAULT_BASE_URL) === normalizeBaseUrl(b ?? DEFAULT_BASE_URL);
}
var LEGACY_HOST_KEYS = ["auth", "endpoint", "environmentUrl", "workspaceId"];
function isGrant(v) {
  return isObj3(v) && typeof v.accessToken === "string" && v.accessToken !== "";
}
function legacyGrantOf(b) {
  return !isGrant(b.oauth) && isObj3(b.auth) && isObj3(b.auth.oauth) ? b.auth.oauth : undefined;
}
function checkConfig(file) {
  if (!isObj3(file))
    return [];
  if (isNewer(file)) {
    return [{ path: "schemaVersion", message: `This file is schema version ${file.schemaVersion}, newer than this plugin understands; update the plugin.` }];
  }
  const issues = [];
  const hosts = isObj3(file.hosts) ? file.hosts : {};
  const byWorkspace = new Map;
  for (const h of Object.keys(hosts).filter((k) => isObj3(hosts[k]))) {
    const block = hosts[h];
    const peer = str2(block.peerName);
    if (!peer)
      continue;
    const ws = str2(block.workspace) ?? h;
    const peers = byWorkspace.get(ws) ?? new Map;
    peers.set(peer, [...peers.get(peer) ?? [], h]);
    byWorkspace.set(ws, peers);
  }
  for (const [ws, peers] of byWorkspace) {
    if (peers.size < 2)
      continue;
    const list = [...peers].map(([p, hs]) => `${hs.join(", ")}: "${p}"`).join("; ");
    issues.push({ path: "hosts", message: `Hosts in workspace "${ws}" use different peerNames (${list}), so the user is split across peers.` });
  }
  return issues;
}
function hostMigration(file, host, deadKeys = [], legacy = v01Reader) {
  if (isNewer(file))
    return { set: {}, remove: [] };
  const f = isObj3(file) ? file : {};
  const hosts = isObj3(f.hosts) ? f.hosts : {};
  const block = isObj3(hosts[host]) ? hosts[host] : {};
  const set = {};
  const drop = [];
  const grant = legacyGrantOf(block);
  if (grant)
    set.oauth = grant;
  if (!isMigrated(block)) {
    const old = { ...legacy(f, host) };
    const signedIn = isGrant(block.oauth) || grant !== undefined;
    if (old.baseUrl && sameServer(old.baseUrl, undefined))
      old.baseUrl = undefined;
    for (const key of MOVABLE) {
      if (signedIn && (key === "apiKey" || key === "baseUrl"))
        continue;
      if (old[key] !== undefined && block[key] !== old[key])
        set[key] = old[key];
      else if (old[key] === undefined && block[key] !== undefined)
        drop.push(key);
    }
    set.schemaVersion = CONFIG_SCHEMA_VERSION;
  }
  const remove = [...drop, ...LEGACY_HOST_KEYS, ...deadKeys].filter((k) => (k in block) && !(k in set));
  return { set, remove };
}
function effectiveBlock(file, host, legacy) {
  return writeBlock(structuredClone(isObj3(file) ? file : {}), host, hostMigration(file, host, [], legacy));
}
function hostBlock(file, host) {
  if (host === "__proto__" || host === "constructor" || host === "prototype")
    throw new Error(`invalid host name: ${host}`);
  if (!isObj3(file.hosts))
    file.hosts = {};
  return isObj3(file.hosts[host]) ? file.hosts[host] : file.hosts[host] = {};
}
function writeBlock(file, host, { set, remove }) {
  const block = hostBlock(file, host);
  Object.assign(block, set);
  for (const k of remove)
    delete block[k];
  return block;
}
// src/credential.ts
function signInExpired(cred) {
  return cred.source === "oauth" && (cred.reauthRequired === true || cred.expired === true && !!cred.expiresAt && !cred.error);
}
// plugin.json
var plugin_default = {
  $schema: "https://agent-plugins.org/schemas/1.1.0/plugin.schema.json",
  name: "honcho",
  displayName: "Honcho",
  version: "0.1.0",
  description: "Persistent memory for your coding agent, powered by Honcho. Remembers who you are, what you prefer, and what you were working on across sessions, projects, and agents.",
  author: {
    name: "Plastic Labs",
    email: "hello@plasticlabs.ai",
    url: "https://plasticlabs.ai"
  },
  homepage: "https://github.com/plastic-labs/honcho/tree/main/integrations/agent-plugin",
  repository: "https://github.com/plastic-labs/honcho",
  license: "MIT",
  privacyPolicyUrl: "https://app.honcho.dev/privacy",
  termsOfServiceUrl: "https://app.honcho.dev/tos",
  keywords: [
    "honcho",
    "memory",
    "persistent-memory",
    "context",
    "personalization",
    "mcp"
  ]
};

// src/names.ts
var HOST = "agent-plugin";
var AI_PEER = "agent";
var PLUGIN_VERSION = plugin_default.version;
function toPeerId(name) {
  return name.replace(/[^A-Za-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "user";
}
var legacy = (file, host) => v01Reader({ hosts: file.hosts }, host);

// src/cli.ts
var CLIENT_ID = "agent-plugin-honcho";
var FALLBACK_CLIENT_ID = "honcho-cli";
var SOURCE = "agent-plugin";
var CHECK_SECONDS = 25;
var ID = /^[A-Za-z0-9_-]+$/;
var script = process.argv[1] ?? "honcho.mjs";
var pendingPath = () => join3(dirname2(configPath()), "agent-plugin-signin.json");
function out(...lines) {
  for (const line of lines)
    console.log(line);
}
function readPending() {
  try {
    const p = JSON.parse(readFileSync3(pendingPath(), "utf8"));
    return p.expiresAt > Date.now() / 1000 ? p : null;
  } catch {
    return null;
  }
}
function clearPending() {
  if (existsSync3(pendingPath()))
    unlinkSync2(pendingPath());
}
function openBrowser(url) {
  const cmd = process.platform === "darwin" ? "open" : process.platform === "win32" ? "explorer" : "xdg-open";
  try {
    spawn(cmd, [url], { stdio: "ignore", detached: true }).on("error", () => {}).unref();
  } catch {}
}
function peerLine(set) {
  if (!set)
    return 'not set (the hooks fall back to your OS user name, with characters other than letters, digits, "_" and "-" replaced by "-")';
  const id = toPeerId(set);
  return id === set ? set : `${id} (the configured "${set}" has characters Honcho ids do not allow; run use --peer to pick one)`;
}
function captureLine(cred) {
  if (!cred)
    return "off (not signed in)";
  if (cred.source === "env")
    return "on (HONCHO_API_KEY in this shell; hooks see it only if the client passes it through)";
  if (cred.source === "apiKey")
    return "on (API key)";
  if (signInExpired(cred))
    return "off (signed out: the sign-in expired, so sign in again)";
  if (cred.expired && cred.expiresAt)
    return `on (signed in, but the last token refresh failed${cred.error ? ` with ${cred.error}` : ""}; the hooks retry it)`;
  return cred.expiresAt ? "on (signed in; the token refreshes on its own)" : "on (signed in)";
}
async function status() {
  const block = effectiveBlock(readConfigFile(), HOST, legacy);
  const config = loadConfig({
    host: HOST,
    defaults: { aiPeer: AI_PEER },
    legacy
  });
  const cred = await ensureFreshCredential({
    path: configPath(),
    host: HOST,
    baseUrl: config.baseUrl,
    legacy
  }).catch(() => null);
  out(`config: ${configPath()} (hosts.${HOST})`, `capture: ${captureLine(cred)}`, `server: ${config.baseUrl}`, `workspace: ${config.workspace}`, `user peer: ${peerLine(block.peerName)}`, `agent peer: ${config.aiPeer}`, `prompt context: ${block.promptContext === true ? "on" : "off"}`, ...config.warnings.map((w) => `warning: ${w}`));
}
async function startSignIn() {
  const config = loadConfig({
    host: HOST,
    defaults: { aiPeer: AI_PEER },
    legacy
  });
  if (!isCloud(config.baseUrl)) {
    out(`Sign-in is for Honcho cloud; ${config.baseUrl} uses an API key.`, `Ask the user to run this in their own terminal and paste the key there: node ${script} set-key`);
    return;
  }
  let clientId = CLIENT_ID;
  let device;
  try {
    device = await requestDeviceCode({ clientId, source: SOURCE });
  } catch (e) {
    if (!(e instanceof OAuthError) || !["invalid_client", "unauthorized_client"].includes(e.code))
      throw e;
    clientId = FALLBACK_CLIENT_ID;
    device = await requestDeviceCode({ clientId, source: SOURCE });
  }
  const pending = {
    ...device,
    clientId,
    expiresAt: Math.floor(Date.now() / 1000) + device.expiresIn
  };
  mkdirSync2(dirname2(pendingPath()), { recursive: true });
  writeFileSync2(pendingPath(), JSON.stringify(pending), { mode: 384 });
  openBrowser(device.verificationUriComplete);
  out(`Open ${device.verificationUriComplete} and confirm the code ${device.userCode}.`, ...clientId === FALLBACK_CLIENT_ID ? [
    `The approval page will say "Honcho CLI"; the sign-in is still this plugin's own.`
  ] : [], `The code expires in ${Math.round(device.expiresIn / 60)} minutes. Then run: node ${script} check`);
}
async function checkSignIn() {
  const pending = readPending();
  if (!pending) {
    out("none: no sign-in in progress. Start one with: node " + script + " sign-in");
    return;
  }
  const remaining = pending.expiresAt - Math.floor(Date.now() / 1000);
  try {
    const tokens = await pollForToken({ ...pending, expiresIn: Math.min(remaining, CHECK_SECONDS) }, { clientId: pending.clientId });
    await saveGrant(configPath(), HOST, tokens);
  } catch (e) {
    if (!(e instanceof OAuthError))
      throw e;
    if (e.code === "expired_token" && remaining > CHECK_SECONDS) {
      out(`waiting: not approved yet. Run node ${script} check again.`);
      return;
    }
    clearPending();
    out(e.code === "access_denied" ? "denied: the user declined the sign-in." : "expired: the code expired. Start again with: node " + script + " sign-in");
    return;
  }
  clearPending();
  out("approved: signed in. Automatic capture starts with the next session.");
}
function flag(args, name) {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : undefined;
}
async function use(args) {
  const patch = {};
  const ids = [
    ["workspace", "workspace"],
    ["peerName", "peer"],
    ["aiPeer", "ai-peer"]
  ];
  for (const [key, name] of ids) {
    const v = flag(args, name);
    if (v === undefined)
      continue;
    if (!ID.test(v)) {
      out(`--${name} may contain only letters, digits, "_" and "-": "${v}"`);
      process.exitCode = 1;
      return;
    }
    patch[key] = v;
  }
  const baseUrl = flag(args, "base-url");
  if (baseUrl !== undefined)
    patch.baseUrl = isCloud(baseUrl) ? undefined : normalizeBaseUrl(baseUrl);
  const pc = flag(args, "prompt-context");
  if (pc !== undefined)
    patch.promptContext = pc === "on";
  if (!Object.keys(patch).length) {
    out("Nothing to change. Flags: --workspace, --peer, --ai-peer, --base-url, --prompt-context on|off");
    process.exitCode = 1;
    return;
  }
  await saveHost(configPath(), HOST, patch, legacy);
  await status();
}
async function readSecret() {
  let key = "";
  if (!process.stdin.isTTY) {
    for await (const chunk of process.stdin)
      key += String(chunk);
    return key.trim();
  }
  process.stderr.write("Honcho API key (input hidden): ");
  process.stdin.setRawMode?.(true);
  let done = false;
  try {
    for await (const chunk of process.stdin) {
      for (const ch of String(chunk)) {
        if (ch === "\x03") {
          process.stdin.setRawMode?.(false);
          process.stderr.write(`
`);
          process.exit(1);
        }
        if (ch === "\r" || ch === `
`) {
          done = true;
          break;
        }
        if (ch === "" || ch === "\b")
          key = key.slice(0, -1);
        else if (ch >= " ")
          key += ch;
      }
      if (done)
        break;
    }
  } finally {
    process.stdin.setRawMode?.(false);
    process.stderr.write(`
`);
  }
  return key.trim();
}
async function setKey() {
  const key = await readSecret();
  if (!key) {
    out("No key entered; nothing changed.");
    process.exitCode = 1;
    return;
  }
  await saveHost(configPath(), HOST, { apiKey: key }, legacy);
  out(`Saved the key to hosts.${HOST}.`);
  await status();
}
async function signOut() {
  await saveGrant(configPath(), HOST, null);
  await saveHost(configPath(), HOST, { apiKey: undefined }, legacy);
  clearPending();
  out("Signed out: automatic capture is off. The skills keep working through the MCP tools.");
}
var commands = {
  status,
  "sign-in": startSignIn,
  check: checkSignIn,
  use,
  "set-key": setKey,
  "sign-out": signOut
};
var [command = "status", ...args] = process.argv.slice(2);
var run = commands[command];
if (!run) {
  out(`Unknown command "${command}". Commands: ${Object.keys(commands).join(", ")}`);
  process.exitCode = 1;
} else {
  Promise.resolve(run(args)).catch((e) => {
    out(`error: ${e instanceof Error ? e.message : String(e)}`);
    process.exitCode = 1;
  });
}
