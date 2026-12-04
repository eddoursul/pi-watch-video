/**
 * pi-watch-video: the `watch_video` tool shows a video file on this computer to a model whose server is Lamina and
 * reads video (Lamina's Qwen and Hy4-flash models); other models that read pictures get its frames.
 *
 * pi's messages have no video content, so the tool's result is text, with the file's path, size and time in its
 * details. Before each request the `context` hook checks the model (Chat Completions or Anthropic Messages, a server
 * whose model list gives it "video" and whose health says Lamina) and the file (unchanged since it was watched); the
 * request hook then attaches
 * the video after the tool's result, as pi attaches a tool result's images: an OpenAI `video_url` part in a user
 * message, or a `video` block in the user message of the tool results, with a `file://` URL. The server reads the
 * file itself, nothing is encoded or sent but the path: the file's own for a server on this computer, a network
 * share's for one elsewhere (the path itself, or through this computer's shared folder or mapped drive that holds
 * it). A server elsewhere that cannot reach the file gets it uploaded once (Lamina's POST /v1/media), then its
 * reference every request. A video that cannot be shown gets a note in its result instead.
 */

import { execFile } from "node:child_process";
import { stat } from "node:fs/promises";
import { homedir, hostname } from "node:os";
import { extname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
  attachVideos,
  clock,
  describeFrames,
  describeVideo,
  frameTimes,
  healthUrl,
  inMediaPath,
  inputModalities,
  isLaminaHealth,
  isLocalHost,
  isVideoApi,
  mediaPathOf,
  mediaUrl,
  modelsUrl,
  PROBE_ENTRIES,
  probeFacts,
  SHARES_SCRIPT,
  type Share,
  sharedPath,
  sharesOf,
  type Uploads,
  uploadedUrl,
  type VideoApi,
  type VideoDetails,
  type VideoFacts,
  type VideoPart,
} from "./core.ts";

const TOOL = "watch_video";

/** Taken as videos by their extension where ffprobe is not on the PATH. */
const VIDEO_EXTENSIONS = new Set(
  ".3gp .avi .flv .m2ts .m4v .mkv .mov .mp4 .mpeg .mpg .mts .ogv .ts .webm .wmv".split(" "),
);

type Model = NonNullable<ExtensionContext["model"]>;

/** Each server's answer for a model: its input modalities and media folder, or why they are not known (not kept: asked
 *  again). */
const modalities = new Map<string, Promise<ServerFacts | string>>();

/** The headers the model's own requests carry: its API key as the API's client sends it (Lamina takes either). */
async function authHeaders(ctx: ExtensionContext, model: Model, api: VideoApi): Promise<Record<string, string>> {
  const headers: Record<string, string> = {};
  const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
  if (auth.ok) {
    if (auth.apiKey && api === "anthropic-messages") headers["x-api-key"] = auth.apiKey;
    else if (auth.apiKey) headers.Authorization = `Bearer ${auth.apiKey}`;
    for (const [k, v] of Object.entries(auth.headers ?? {})) if (typeof v === "string") headers[k] = v;
  }
  return headers;
}

/** What the model's server's model list says of it: its input modalities, and the folder whose files alone the
 *  server reads (undefined: any file; "": none); and whether the server is Lamina. */
interface ServerFacts {
  modalities: string[];
  mediaPath?: string;
  lamina: boolean;
}

/** Whether the server is Lamina by its health (no answer: not). */
async function isLamina(url: string, headers: Record<string, string>): Promise<boolean> {
  try {
    const r = await fetch(url, { headers, signal: AbortSignal.timeout(10_000) });
    return r.ok && isLaminaHealth(await r.json());
  } catch {
    return false;
  }
}

async function readModalities(ctx: ExtensionContext, model: Model, api: VideoApi): Promise<ServerFacts | string> {
  const url = modelsUrl(model.baseUrl, api);
  const headers = await authHeaders(ctx, model, api);
  try {
    const r = await fetch(url, { headers, signal: AbortSignal.timeout(10_000) });
    if (!r.ok) return `its server's model list (${url}) answered ${r.status}`;
    const list = await r.json();
    const modalities = inputModalities(list, model.id);
    if (!modalities) return `its server's model list (${url}) does not say what it takes`;
    // the health asked only of a server that lists video: a cloud provider's is not
    const lamina = modalities.includes("video") && (await isLamina(healthUrl(model.baseUrl, api), headers));
    return { modalities, mediaPath: mediaPathOf(list, model.id), lamina };
  } catch (e) {
    return `its server's model list (${url}) could not be read: ${(e as Error).message}`;
  }
}

function modelModalities(ctx: ExtensionContext, model: Model, api: VideoApi, fresh: boolean) {
  const key = `${api}\n${model.baseUrl}\n${model.id}`;
  const known = fresh ? undefined : modalities.get(key);
  if (known) return known;
  const asked = readModalities(ctx, model, api);
  modalities.set(key, asked);
  void asked.then((r) => {
    if (typeof r === "string" && modalities.get(key) === asked) modalities.delete(key);
  });
  return asked;
}

/** The current model's API, whether its server is on this computer, whether it hears a video's sound, the folder
 *  whose files alone it reads (undefined: any file; "": none) and whether the server is Lamina, the one server the
 *  videos go to. */
interface VideoInput {
  api: VideoApi;
  local: boolean;
  sound: boolean;
  mediaPath?: string;
  lamina: boolean;
}

/** The current model's {@link VideoInput}, or why it cannot be shown a video. */
async function videoInput(
  ctx: ExtensionContext,
  fresh: boolean,
): Promise<VideoInput | string> {
  const model = ctx.model;
  if (!model) return "no model is selected";
  const api = model.api;
  if (!isVideoApi(api))
    return `${model.id} is served through pi's ${api} API (videos go to openai-completions and anthropic-messages)`;
  const facts = await modelModalities(ctx, model, api, fresh);
  if (typeof facts === "string") return `${model.id}: ${facts}`;
  const m = facts.modalities;
  if (!m.includes("video")) return `${model.id} does not take video (its server lists ${m.join(", ")})`;
  const local = isLocalHost(model.baseUrl);
  return { api, local, sound: m.includes("audio"), mediaPath: facts.mediaPath, lamina: facts.lamina };
}

/** This computer's shared folders and mapped drives (Windows), asked once a session: none where asking fails. */
let shares: Promise<Share[]> | undefined;

function localShares(): Promise<Share[]> {
  shares ??= new Promise((done) => {
    const args = ["-NoProfile", "-NonInteractive", "-Command", SHARES_SCRIPT];
    execFile("powershell.exe", args, { timeout: 30_000, windowsHide: true }, (err, stdout) => {
      let found: Share[] = [];
      try {
        if (!err) found = sharesOf(JSON.parse(String(stdout).replace(/^\uFEFF/, "")), hostname());
      } catch {}
      if (err) shares = undefined;   // asked again next time
      done(found);
    });
  });
  return shares;
}

/** The files uploaded to the models' servers this session. */
const uploads: Uploads = new Map();

/** The URL the model's server reads a file by: its path on this computer's server, else its network path's (each
 *  where the server's media folder, if it names one, holds it), else an upload to the server (sent once; `again`:
 *  where it refused it before too); or why there is none (a server that is not Lamina, which reads these otherwise or
 *  not at all: isLaminaHealth). */
async function serverUrl(
  ctx: ExtensionContext,
  input: Pick<VideoInput, "api" | "local" | "mediaPath" | "lamina">,
  file: Pick<VideoDetails, "path" | "size" | "mtimeMs">,
  signal?: AbortSignal,
  again = false,
): Promise<{ url: string } | string> {
  if (!input.lamina) {
    const health = ctx.model ? healthUrl(ctx.model.baseUrl, input.api) : "its /health";
    return `the model's server is not Lamina (${health} does not answer "service": "lamina"), and this extension ` +
      "sends videos to Lamina alone";
  }
  const windows = process.platform === "win32";
  const reads = (path: string) => input.mediaPath === undefined || inMediaPath(path, input.mediaPath, windows);
  if (input.local && reads(file.path)) return { url: pathToFileURL(file.path).href };
  const unc = windows ? sharedPath(file.path, await localShares()) : undefined;
  if (unc && reads(unc)) return { url: pathToFileURL(unc).href };
  const model = ctx.model;
  if (!model) return "no model is selected";
  const url = mediaUrl(model.baseUrl, input.api);
  const up = await uploadedUrl(url, file, await authHeaders(ctx, model, input.api), uploads, signal, again);
  if (typeof up !== "string") return up;
  if (!input.local && !unc) return `the model's server is on another computer, the file on no network share, and ${up}`;
  return input.mediaPath
    ? `the model's server reads the files in ${input.mediaPath} alone, and ${up}`
    : `the model's server reads no file it is named (it listens beyond its computer), and ${up}`;
}

/** The URL a watched video is attached by now, or why it is not shown; `signal`: the turn's (an upload ends with it). */
async function videoUrl(
  ctx: ExtensionContext,
  d: VideoDetails,
  input: VideoInput,
  signal: AbortSignal | undefined,
): Promise<{ url: string } | string> {
  try {
    const s = await stat(d.path);
    if (s.size !== d.size || s.mtimeMs !== d.mtimeMs) return "the file changed after it was watched (watch it again)";
  } catch {
    return "the file is no longer there";
  }
  return serverUrl(ctx, input, d, signal);
}

function resolvePath(input: string, cwd: string): string {
  let p = input.trim().replace(/^@/, "");
  if (/^file:/i.test(p)) return fileURLToPath(p);
  if (p === "~" || p.startsWith("~/") || p.startsWith("~\\")) p = homedir() + p.slice(1);
  return resolve(cwd, p);
}

/** The video's facts by ffprobe; none without ffprobe on the PATH, for a file with a video's extension. */
function probe(path: string, signal: AbortSignal | undefined): Promise<VideoFacts> {
  const args = ["-v", "error", "-show_entries", PROBE_ENTRIES, "-of", "json", path];
  const options = { signal, timeout: 60_000, maxBuffer: 4 << 20, windowsHide: true };
  return new Promise((done, fail) => {
    execFile("ffprobe", args, options, (err, stdout, stderr) => {
      if ((err as NodeJS.ErrnoException | null)?.code === "ENOENT") {
        if (VIDEO_EXTENSIONS.has(extname(path).toLowerCase())) done({});
        else fail(new Error(`${path} is not a video by its extension (ffprobe, to look inside, is not on the PATH)`));
        return;
      }
      if (err) {
        const line = String(stderr).trim().split("\n")[0].replace(`${path}: `, "");   // "<path>: <what is wrong>"
        fail(new Error(`ffprobe cannot read ${path}: ${line || err.message}`));
        return;
      }
      let facts: VideoFacts | string;
      try {
        facts = probeFacts(JSON.parse(String(stdout)));
      } catch {
        facts = "ffprobe's answer is not JSON";
      }
      if (typeof facts === "string") fail(new Error(`${path} is not a video: ${facts}`));
      else done(facts);
    });
  });
}

/** A frame at `at` seconds from the file's start (ffmpeg's -ss) as a JPEG, its pixels square, at most 768 pixels a
 *  side. */
function frameJpeg(path: string, at: number, signal: AbortSignal | undefined): Promise<Buffer> {
  const scale = "scale=iw*sar:ih,setsar=1,scale='min(768,iw)':'min(768,ih)':force_original_aspect_ratio=decrease";
  const args = ["-nostdin", "-v", "error", "-ss", at.toFixed(3), "-i", path, "-map", "0:V:0", "-frames:v", "1"];
  args.push("-vf", scale, "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1");
  const options = { signal, encoding: "buffer" as const, timeout: 60_000, maxBuffer: 16 << 20, windowsHide: true };
  return new Promise((done, fail) => {
    execFile("ffmpeg", args, options, (err, stdout, stderr) => {
      if ((err as NodeJS.ErrnoException | null)?.code === "ENOENT") fail(new Error("ffmpeg is not on the PATH"));
      else if (err || stdout.length === 0) {
        const line = String(stderr).trim().split("\n")[0] || err?.message;
        fail(new Error(`ffmpeg gave no frame at ${clock(at)}${line ? `: ${line}` : ""}`));
      } else done(stdout);
    });
  });
}

/** The frames at `times` (seconds from the video's start) as pictures, four ffmpeg runs at once. */
async function framePictures(d: VideoDetails, times: number[], signal: AbortSignal | undefined) {
  const jpegs: Buffer[] = new Array(times.length);
  let next = 0;
  const run = async () => {
    for (let i = next++; i < times.length; i = next++)
      jpegs[i] = await frameJpeg(d.path, (d.offset ?? 0) + times[i], signal);
  };
  await Promise.all(Array.from({ length: Math.min(4, times.length) }, run));
  return jpegs.map((b) => ({ type: "image" as const, data: b.toString("base64"), mimeType: "image/jpeg" }));
}

/** A watch_video result that shows the video: its call's id, its content (a note can be added) and its details. */
type Watched = { toolCallId: string; content: unknown[]; details: VideoDetails };

/** (generic, so that a list of pi's messages narrows to its watched results) */
function isWatched<T>(m: T): m is T & Watched {
  const r = m as { role?: string; toolName?: string; isError?: boolean; details?: VideoDetails };
  // (a result of pictures holds its frames itself)
  return r.role === "toolResult" && r.toolName === TOOL && !r.isError && typeof r.details?.path === "string" &&
    r.details.frames === undefined;
}

export default function watchVideo(pi: ExtensionAPI) {
  /** The videos the `context` hook chose for its request, which the request hook attaches (to that request and to
   *  pi's cache warming's replays of it). */
  let pending: { model: string; api: VideoApi; videos: Map<string, VideoPart> } | undefined;

  pi.registerTool({
    name: TOOL,
    label: "Watch video",
    description:
      "Watch a video file on this computer, or a part of it. The video is shown to you in the message after the " +
      "tool's result: frames sampled across it, each after its time, so you can tell what happens in it and when (a " +
      "model that takes no video gets some of its frames as pictures). A part gets as many frames as a whole video, " +
      "closer together and larger: watch a long video whole first, then the parts that matter. Sound is included " +
      "only where the result says so.",
    promptSnippet: "Watch a video file or a part of it: its frames, with their times, are shown to you",
    promptGuidelines: ["Use watch_video, not read, to see a video file (mp4, mkv, webm, mov, avi and others)."],
    parameters: Type.Object({
      path: Type.String({ description: "The video file's path, absolute or relative to the working directory" }),
      start: Type.Optional(
        Type.Number({ minimum: 0, description: "Where the part to watch starts, in seconds (750 for 12:30)" }),
      ),
      end: Type.Optional(Type.Number({ minimum: 0, description: "Where the part to watch ends, in seconds" })),
    }),
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const path = resolvePath(params.path, ctx.cwd);
      const s = await stat(path).catch(() => undefined);
      if (!s) throw new Error(`${path} does not exist`);
      if (!s.isFile()) throw new Error(`${path} is not a file`);
      const { start, end } = params;
      if (start !== undefined && end !== undefined && end <= start) throw new Error("end must be after start");
      const details: VideoDetails = { path, size: s.size, mtimeMs: s.mtimeMs, ...(await probe(path, signal)) };
      if (start !== undefined) details.start = start;
      if (end !== undefined) details.end = end;
      const length = details.duration;
      if (length !== undefined && start !== undefined && start >= length)
        throw new Error(`The video is ${clock(length)} long: its part cannot start at ${clock(start)}`);
      const input = await videoInput(ctx, true);
      // (a new watch: an upload the server refused before is tried again)
      const shown = typeof input === "string" ? undefined : await serverUrl(ctx, input, details, signal, true);
      const why = typeof input === "string" ? "the model takes no video" : typeof shown === "string" ? shown : undefined;
      if (why === undefined && typeof input !== "string")
        return { content: [{ type: "text", text: describeVideo(details, input.sound) }], details };
      // a model that reads pictures: frames of it as pictures
      if (!ctx.model?.input.includes("image")) {
        // (a share helps only a Lamina server that cannot reach the file)
        const share =
          typeof input === "string" || !input.lamina ? "" : " Share its folder, or name the video by its network path.";
        throw new Error(`The video cannot be shown: ${typeof input === "string" ? input : why}.${share}`);
      }
      if (length === undefined)
        throw new Error(`The video cannot be shown: ${why}, and without ffprobe its frames' times are not known.`);
      details.frames = frameTimes(start ?? 0, Math.min(end ?? length, length));
      const pictures = await framePictures(details, details.frames, signal);
      return { content: [{ type: "text", text: describeFrames(details, why ?? "") }, ...pictures], details };
    },
  });

  pi.on("context", async (event, ctx) => {
    let next: typeof pending;
    try {
      const watched = event.messages.filter(isWatched);
      if (watched.length === 0) return undefined;
      const input = await videoInput(ctx, false);
      const videos = new Map<string, VideoPart>();
      let noted = false;
      for (const m of watched) {
        const shown = typeof input === "string" ? input : await videoUrl(ctx, m.details, input, ctx.signal);
        if (typeof shown === "string") {
          m.content.push({ type: "text", text: `[The video is not shown: ${shown}.]` });
          noted = true;
        } else {
          const { path, start, end } = m.details;
          videos.set(m.toolCallId, { path, url: shown.url, start, end });
        }
      }
      if (videos.size > 0 && typeof input !== "string" && ctx.model)
        next = { model: ctx.model.id, api: input.api, videos };
      return noted ? { messages: event.messages } : undefined;
    } finally {
      // (set once settled: meanwhile a replay of the request before is given that request's videos)
      pending = next;
    }
  });

  // pending is kept after the request: pi's cache warming sends the same request again through this hook
  pi.on("before_provider_request", (event) => {
    const p = pending;
    if (!p || (event.payload as { model?: unknown } | null)?.model !== p.model) return undefined;
    return attachVideos(event.payload, p.videos, p.api);
  });
}
