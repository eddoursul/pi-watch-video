/**
 * What the extension decides without pi: the request's video parts, the server's checks, ffprobe's facts and the
 * tool result's text.
 */

import { openAsBlob } from "node:fs";
import { pathToFileURL } from "node:url";

/** A watched video, as its tool result's details keep it. */
export interface VideoDetails {
  /** The file's absolute path. */
  path: string;
  size: number;
  mtimeMs: number;
  /** The video stream's seconds (else the file's, its longest stream's), where ffprobe told. */
  duration?: number;
  width?: number;
  height?: number;
  /** The video stream's first frame's time from the file's start (its start_time less the file's), which a frame's
   *  seek adds: ffmpeg's -ss counts from the file's start_time. */
  offset?: number;
  /** A TS or PS file's video stream's first timestamp (its start_time): ffmpeg's seek in those lands on the first
   *  keyframe after its time (their demuxers know no keyframes), so a frame is sought {@link SEEK_BACK_S} earlier and
   *  cut by the file's own timestamps. */
  clock?: number;
  /** The part watched, seconds from the start. */
  start?: number;
  end?: number;
  /** The times of the frames the result holds as pictures, for a model that takes no video. */
  frames?: number[];
}

/** What ffprobe tells of a video. */
export type VideoFacts = Pick<VideoDetails, "duration" | "width" | "height" | "offset" | "clock">;

/** How far before a frame a TS or PS file is sought ({@link VideoDetails.clock}): its seek lands on the first keyframe
 *  after that, which is before the frame where keyframes come at most this far apart (x264's and NVENC's default
 *  interval, 250 frames, is 10.4 s at 24 fps, 16.7 s at 15). */
export const SEEK_BACK_S = 20;

/** A video to attach: its file's path (the label), the URL the server reads it from, the part watched. */
export interface VideoPart {
  path: string;
  url: string;
  start?: number;
  end?: number;
}

/** The provider APIs whose requests get videos: pi's Chat Completions and Anthropic Messages. */
export const VIDEO_APIS = ["openai-completions", "anthropic-messages"] as const;
export type VideoApi = (typeof VIDEO_APIS)[number];

export function isVideoApi(api: string): api is VideoApi {
  return (VIDEO_APIS as readonly string[]).includes(api);
}

/** A provider's model list: Chat Completions base URLs end in /v1, Anthropic's do not (its client adds /v1/...). */
export function modelsUrl(baseUrl: string, api: VideoApi): string {
  const base = baseUrl.replace(/\/+$/, "");
  return api === "anthropic-messages" ? `${base}/v1/models` : `${base}/models`;
}

/** A Lamina server's uploads (POST /v1/media): its base URL as {@link modelsUrl} takes it. */
export function mediaUrl(baseUrl: string, api: VideoApi): string {
  const base = baseUrl.replace(/\/+$/, "");
  return api === "anthropic-messages" ? `${base}/v1/media` : `${base}/media`;
}

/** A server's health (GET /health), at its root: a Chat Completions base URL without its /v1. */
export function healthUrl(baseUrl: string, api: VideoApi): string {
  const base = baseUrl.replace(/\/+$/, "");
  return `${api === "anthropic-messages" ? base : base.replace(/\/v1$/, "")}/health`;
}

/**
 * Whether a server's health (GET /health) is Lamina's: `"service": "lamina"`. The videos this extension sends are in
 * Lamina's terms: a `file://` URL of any file the server's `meta.media_path` allows, a share's path, an upload's
 * reference, the parts' `video_start` and `video_end`, Anthropic's `video` block. Another server that lists video
 * reads them otherwise or not at all (mainline llama.cpp: a `file://` URL only with its `--media-path`, as a path in
 * that folder, and no uploads), so its models get frames.
 */
export function isLaminaHealth(health: unknown): boolean {
  return (health as Json | null)?.service === "lamina";
}

type Json = Record<string, unknown>;

/** A request's signal: `signal` (the turn's: Esc), and `ms` at most. */
export function within(ms: number, signal?: AbortSignal): AbortSignal {
  return signal ? AbortSignal.any([signal, AbortSignal.timeout(ms)]) : AbortSignal.timeout(ms);
}

/** The files a server was sent, by its upload URL and the file (path, size and time): the server's id for each, or
 *  why it refused the file (an answer of 4xx: a file over its request limit, a server without uploads). */
export type Uploads = Map<string, { id: string } | { refused: string }>;

/**
 * The file sent once to a server that keeps uploads (Lamina: POST /v1/media, the bytes as the body), named after
 * that by the reference it answers (`lamina-media:<id>`); a file sent before is checked there first (GET
 * /v1/media/<id>) and sent again where the server no longer has it (restarted, or its room taken by later uploads).
 * Its URL, or why there is none (a server that takes no uploads, a file over its request limit). A file the server
 * refused is not sent again unless `again` (a new watch); a failure to reach the server is not remembered.
 */
export async function uploadedUrl(
  url: string,
  file: Pick<VideoDetails, "path" | "size" | "mtimeMs">,
  headers: Record<string, string>,
  uploads: Uploads,
  signal?: AbortSignal,
  again = false,
): Promise<{ url: string } | string> {
  const key = [url, file.path, file.size, file.mtimeMs].join("\n");
  const known = uploads.get(key);
  if (known && "refused" in known && !again) return known.refused;
  try {
    if (known && "id" in known) {
      const r = await fetch(`${url}/${known.id}`, { headers, signal: within(10_000, signal) });
      if (r.ok) return { url: `lamina-media:${known.id}` };
    }
    uploads.delete(key);
    const r = await fetch(url, {
      method: "POST",
      headers: { ...headers, "Content-Type": "application/octet-stream" },
      body: await openAsBlob(file.path),
      signal,
    });
    if (!r.ok) {
      const error = ((await r.json().catch(() => undefined)) as { error?: { message?: string } } | undefined)?.error;
      const why = `its upload to ${url} was answered ${r.status}${error?.message ? `: ${error.message}` : ""}`;
      if (r.status >= 400 && r.status < 500) uploads.set(key, { refused: why });
      return why;
    }
    const j = (await r.json()) as { id?: unknown; url?: unknown };
    if (typeof j.id !== "string" || typeof j.url !== "string") return `${url} did not answer an upload's reference`;
    uploads.set(key, { id: j.id });
    return { url: j.url };
  } catch (e) {
    return `its upload to ${url} failed: ${(e as Error).message}`;
  }
}

/** What a Lamina server's check (POST /v1/media/check) says of a video's URL and part: it reads it (`bytes`: the size
 *  of the file it reads, where it reads one), it reads no file there (`unreadable`: another way may do: a share's
 *  path, an upload), or why not (any other refusal: the part, the file's video, a server without the check). */
export type Checked = { ok: true; bytes?: number } | { ok: false; unreadable: boolean; why: string };

/** A video's URL and part as a Lamina server's check (`url`: its POST /v1/media/check) plans them for a request. */
export async function checkedVideo(
  url: string,
  video: string,
  part: Pick<VideoDetails, "start" | "end">,
  headers: Record<string, string>,
  signal?: AbortSignal,
): Promise<Checked> {
  const body: Json = { url: video };
  if (part.start !== undefined) body.video_start = part.start;
  if (part.end !== undefined) body.video_end = part.end;
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: { ...headers, "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    const j = (await r.json().catch(() => undefined)) as Json | undefined;
    if (r.ok) return { ok: true, bytes: typeof j?.bytes === "number" ? j.bytes : undefined };
    const lacking = `${url} answered 404: the server is a Lamina without the video check`;
    if (r.status === 404) return { ok: false, unreadable: false, why: lacking };
    const error = j?.error as Json | undefined;
    const why = typeof error?.message === "string" ? error.message : `${url} answered ${r.status}`;
    return { ok: false, unreadable: error?.code === "media_unreadable", why };
  } catch (e) {
    return { ok: false, unreadable: false, why: `${url} could not be asked: ${(e as Error).message}` };
  }
}

/** What {@link servedUrl} needs. */
export interface Serving {
  /** The server's uploads, POST /v1/media ({@link mediaUrl}); its check is that and `/check`. */
  media: string;
  file: Pick<VideoDetails, "path" | "size" | "mtimeMs" | "start" | "end">;
  headers: Record<string, string>;
  uploads: Uploads;
  /** The file's network path, where a shared folder or mapped drive of this computer holds it: asked only where the
   *  server reads no file at the file's own path. */
  shared: () => Promise<string | undefined>;
  /** The turn's (Esc): every request ends with it. */
  signal?: AbortSignal;
  /** A new watch: an upload the server refused before is tried again. */
  again?: boolean;
}

/**
 * The URL a Lamina server reads a file's video by, each way checked by the server before it is taken (POST
 * /v1/media/check: the request's own planning, the part's too): the file's own path (a server on this computer, or one
 * that sees the same path: the file it reads must be the same size), its network share's path, else an upload (sent
 * once, named by its reference). A refusal other than "it reads no file there" holds for every way and is the answer;
 * where no way is read, why each was not.
 */
export async function servedUrl(s: Serving): Promise<{ url: string } | string> {
  const check = `${s.media}/check`;
  const unread: string[] = [];
  /** the server's verdict on one way: its URL, undefined (it reads no such file: the next way), or why not */
  const way = async (url: string, size?: number): Promise<{ url: string } | string | undefined> => {
    const c = await checkedVideo(check, url, s.file, s.headers, s.signal);
    if (!c.ok) {
      if (!c.unreadable) return c.why;
      unread.push(c.why);
      return undefined;
    }
    if (size === undefined || c.bytes === size) return { url };
    unread.push(`the server reads another file at ${url} (${c.bytes ?? "no size given"}, not ${size} bytes)`);
    return undefined;
  };
  const own = pathToFileURL(s.file.path).href;
  const read = await way(own, s.file.size);
  if (read !== undefined) return read;
  const unc = await s.shared();
  if (unc !== undefined && pathToFileURL(unc).href !== own) {
    const shared = await way(pathToFileURL(unc).href, s.file.size);
    if (shared !== undefined) return shared;
  }
  const up = await uploadedUrl(s.media, s.file, s.headers, s.uploads, s.signal, s.again);
  if (typeof up === "string") return [...unread, up].join("; ");
  return (await way(up.url)) ?? unread.join("; ");
}

/** A video's label and part: OpenAI's `video_url` part, or a `video` block of an Anthropic image block's shape; a
 *  part of it by qwen-vl-utils' `video_start` and `video_end` (seconds), which Lamina reads beside either. */
function videoParts(video: VideoPart, api: VideoApi): Json[] {
  const label = { type: "text", text: `Attached video from tool result: ${video.path}` };
  const part: Json =
    api === "anthropic-messages"
      ? { type: "video", source: { type: "url", url: video.url } }
      : { type: "video_url", video_url: { url: video.url } };
  if (video.start !== undefined) part.video_start = video.start;
  if (video.end !== undefined) part.video_end = video.end;
  return [label, part];
}

function isTool(m: unknown): boolean {
  return (m as Json | null)?.role === "tool";
}

/** Chat Completions: each run of "tool" messages that holds videos followed by a user message of them. */
function chatMessages(messages: unknown[], videos: ReadonlyMap<string, VideoPart>): unknown[] | undefined {
  const out: unknown[] = [];
  let attached = false;
  for (let i = 0; i < messages.length; ) {
    if (!isTool(messages[i])) {
      out.push(messages[i++]);
      continue;
    }
    const parts: Json[] = [];
    for (; i < messages.length && isTool(messages[i]); i++) {
      const id = (messages[i] as Json).tool_call_id;
      const video = typeof id === "string" ? videos.get(id) : undefined;
      if (video) parts.push(...videoParts(video, "openai-completions"));
      out.push(messages[i]);
    }
    if (parts.length > 0) {
      out.push({ role: "user", content: parts });
      attached = true;
    }
  }
  return attached ? out : undefined;
}

/** Anthropic Messages: the videos after the tool_result blocks of the user message that holds them. */
function anthropicMessages(messages: unknown[], videos: ReadonlyMap<string, VideoPart>): unknown[] | undefined {
  // pi's Anthropic requests give a tool call's id in the characters and length Anthropic allows
  const byId = new Map([...videos].map(([id, v]) => [id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64), v]));
  let attached = false;
  const out = messages.map((m) => {
    const content = (m as Json | null)?.content;
    if ((m as Json | null)?.role !== "user" || !Array.isArray(content)) return m;
    const parts = content.flatMap((b: unknown) => {
      const id = (b as Json | null)?.type === "tool_result" ? (b as Json).tool_use_id : undefined;
      const video = typeof id === "string" ? byId.get(id) : undefined;
      return video ? videoParts(video, "anthropic-messages") : [];
    });
    if (parts.length === 0) return m;
    attached = true;
    return { ...(m as Json), content: [...content, ...parts] };
  });
  return attached ? out : undefined;
}

/**
 * A payload of the API with the videos of its tool results attached, as pi attaches a tool result's images: after
 * the tool results, each labelled with its file. `videos` maps a tool call's id to its video. Undefined when the
 * payload has none of them (the payload itself is not changed). The two shapes reach Lamina's prompt alike: the tool
 * messages, then a user message with the videos.
 */
export function attachVideos(
  payload: unknown,
  videos: ReadonlyMap<string, VideoPart>,
  api: VideoApi,
): Json | undefined {
  const messages = (payload as Json | null)?.messages;
  if (!Array.isArray(messages) || videos.size === 0) return undefined;
  const out = api === "anthropic-messages" ? anthropicMessages(messages, videos) : chatMessages(messages, videos);
  return out ? { ...(payload as Json), messages: out } : undefined;
}

/** A folder of this computer that other computers reach by a network path: a shared folder or a mapped drive. */
export interface Share {
  /** The folder's local path (`E:\Films`, `Z:\`). */
  path: string;
  /** Its network path (`\\this-pc\Films`, `\\nas\media`). */
  unc: string;
}

/** Whether a path is a network share's (`\\host\share\...`, `//host/share/...`), not a Windows device's (`\\.\`). */
export function isSharePath(path: string): boolean {
  const m = /^[\\/]{2}([^\\/]+)[\\/][^\\/]/.exec(path);
  return m !== null && m[1] !== "." && m[1] !== "?";
}

/**
 * The network path a server on another computer reads a file by: the path itself when it is a share's, else its
 * share's path through the deepest of `shares` that holds it. Undefined when no share holds it.
 */
export function sharedPath(path: string, shares: readonly Share[]): string | undefined {
  if (isSharePath(path)) return path;
  const file = path.replace(/\//g, "\\");
  let best: { root: string; unc: string } | undefined;
  for (const s of shares) {
    const root = s.path.replace(/\//g, "\\").replace(/\\+$/, "");
    const inside =
      file.toLowerCase().startsWith(root.toLowerCase()) && (file.length === root.length || file[root.length] === "\\");
    if (root !== "" && inside && (!best || root.length > best.root.length)) best = { root, unc: s.unc };
  }
  return best && best.unc.replace(/\\+$/, "") + file.slice(best.root.length);
}

/** Windows PowerShell's script that lists this computer's shared folders (not the administrative ones) and the
 *  user's mapped drives, as the JSON {@link sharesOf} reads. */
export const SHARES_SCRIPT =
  "[Console]::OutputEncoding = [Text.Encoding]::UTF8; ConvertTo-Json -Compress -Depth 3 -InputObject @{ " +
  "shares = @(Get-CimInstance Win32_Share -Filter 'Type = 0' | Select-Object Name, Path); " +
  "drives = @(Get-CimInstance Win32_MappedLogicalDisk | Select-Object DeviceID, ProviderName) }";

/**
 * The shares of PowerShell's `{shares: Win32_Share (Name, Path)[], drives: Win32_MappedLogicalDisk (DeviceID,
 * ProviderName)[]}`: a shared folder by this computer's name (`host`), a mapped drive by its provider's path.
 */
export function sharesOf(cim: unknown, host: string): Share[] {
  const rows = (key: string) => {
    const list = (cim as Json | null)?.[key];
    return (Array.isArray(list) ? list : []).filter((r): r is Json => typeof r === "object" && r !== null);
  };
  const out: Share[] = [];
  for (const s of rows("shares"))
    if (typeof s.Name === "string" && typeof s.Path === "string" && s.Path !== "")
      out.push({ path: s.Path, unc: `\\\\${host}\\${s.Name}` });
  for (const d of rows("drives"))
    if (typeof d.DeviceID === "string" && typeof d.ProviderName === "string" && isSharePath(`${d.ProviderName}\\x`))
      out.push({ path: `${d.DeviceID}\\`, unc: d.ProviderName });
  return out;
}

function modalitiesOf(entry: Json): string[] | undefined {
  const list = (entry.architecture as Json | undefined)?.input_modalities ?? entry.input_modalities;
  return Array.isArray(list) && list.every((m) => typeof m === "string") ? list : undefined;
}

/** A model's entry in its server's model list: the one that names it, else the list's one chat model (Lamina's,
 *  which serves its model under any name). */
function modelEntry(list: unknown, modelId: string): Json | undefined {
  const data = (list as Json | null)?.data;
  if (!Array.isArray(data)) return undefined;
  const entries = data.filter((e): e is Json => typeof e === "object" && e !== null);
  const named = entries.find((e) => e.id === modelId);
  if (named) return named;
  const chat = entries.filter((e) => {
    const out = (e.architecture as Json | undefined)?.output_modalities;
    return e.alias_of === undefined && (!Array.isArray(out) || out.includes("text"));
  });
  return chat.length === 1 ? chat[0] : undefined;
}

/**
 * A model's input modalities by its server's model list (`GET <baseUrl>/models`): its entry's
 * `architecture.input_modalities` (Lamina's and OpenRouter's lists) or `input_modalities`. A list that does not name
 * the model but has one chat model (Lamina's, which serves its model under any name) gives that one's. Undefined when
 * the list does not say.
 */
export function inputModalities(list: unknown, modelId: string): string[] | undefined {
  const entry = modelEntry(list, modelId);
  return entry && modalitiesOf(entry);
}

/** ffprobe's entries for a file whose facts {@link probeFacts} reads (`-show_entries`, with `-of json`). */
export const PROBE_ENTRIES =
  "format=format_name,duration,start_time:stream=codec_type,width,height,start_time,duration:" +
  "stream_disposition=attached_pic";

/** A video's facts by ffprobe's JSON of {@link PROBE_ENTRIES}, or why the file is not a video. */
export function probeFacts(probe: unknown): VideoFacts | string {
  const format = (probe as Json | null)?.format as Json | undefined;
  // a picture is a one-frame video to ffprobe: image2 (JPEG, BMP, TIFF, ...) or an image pipe (png_pipe, webp_pipe)
  if (typeof format?.format_name === "string" && /^image2$|_pipe$/.test(format.format_name))
    return "it is a picture (read shows pictures)";
  const streams = (probe as Json | null)?.streams;
  const video = (Array.isArray(streams) ? (streams as Json[]) : []).find(
    (s) => s.codec_type === "video" && (s.disposition as Json | undefined)?.attached_pic !== 1,
  );
  if (!video) return "it has no video stream";
  // the video stream's own length (a Matroska stream gives none): the file's runs on where its audio outlasts it
  const duration = [video.duration, format?.duration].map(Number).find((d) => Number.isFinite(d) && d > 0);
  // the stream's offset from the file's start_time (the earliest stream's: a TS file's clock, 1.4 s or hours in),
  // which ffmpeg's -ss counts from; none where ffprobe gives the stream's as N/A
  const fileStart = Number(format?.start_time);
  const offset = Number(video.start_time) - (Number.isFinite(fileStart) ? fileStart : 0);
  const facts: VideoFacts = {};
  if (duration !== undefined) facts.duration = duration;
  if (typeof video.width === "number" && typeof video.height === "number") {
    facts.width = video.width;
    facts.height = video.height;
  }
  if (Number.isFinite(offset) && offset !== 0) facts.offset = offset;
  const clock = Number(video.start_time);
  const unindexed = format?.format_name === "mpegts" || format?.format_name === "mpeg";
  if (unindexed && Number.isFinite(clock)) facts.clock = clock;
  return facts;
}

/** The times of the frames shown as pictures: the middles of equal pieces of the part, one every 5 seconds, 4 to 16. */
export function frameTimes(start: number, end: number): number[] {
  const n = Math.min(16, Math.max(4, Math.ceil((end - start) / 5)));
  return Array.from({ length: n }, (_, i) => start + ((i + 0.5) * (end - start)) / n);
}

/** A time as the results write it: m:ss, or h:mm:ss. */
export function clock(seconds: number): string {
  const s = Math.round(seconds);
  const mmss = `${Math.floor((s % 3600) / 60)}:${String(s % 60).padStart(2, "0")}`;
  return s >= 3600 ? `${Math.floor(s / 3600)}:${mmss.padStart(5, "0")}` : mmss;
}

function megabytes(bytes: number): string {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

/** The video's facts and the part watched, as the results begin. */
function videoFacts(d: VideoDetails): string {
  const facts = [d.duration === undefined ? "" : clock(d.duration), d.width ? `${d.width}x${d.height}` : ""]
    .filter((f) => f !== "")
    .concat(megabytes(d.size));
  const part =
    d.start === undefined && d.end === undefined
      ? ""
      : `, its part from ${clock(d.start ?? 0)} to ${d.end === undefined ? "the end" : clock(d.end)}`;
  return `Video ${d.path} (${facts.join(", ")})${part}`;
}

/** The tool result's text for a video the model's server reads. */
export function describeVideo(d: VideoDetails, sound: boolean): string {
  const what = sound ? "it follows in the next message" : "its frames follow in the next message, without the sound";
  return `${videoFacts(d)}: ${what}.`;
}

/** The tool result's text for frames shown as pictures (`d.frames`), and why they are. */
export function describeFrames(d: VideoDetails, why: string): string {
  const times = (d.frames ?? []).map(clock).join(", ");
  return (
    `${videoFacts(d)}: ${why}, so ${d.frames?.length ?? 0} of its frames follow as pictures, in order, at ${times}` +
    " (without the sound). Watch a shorter part, with start and end, to see more of it."
  );
}
