/**
 * What the extension decides without pi: the request's video parts, the server's checks, ffprobe's facts and the
 * tool result's text.
 */

import { hostname, networkInterfaces } from "node:os";

/** A watched video, as its tool result's details keep it. */
export interface VideoDetails {
  /** The file's absolute path. */
  path: string;
  size: number;
  mtimeMs: number;
  /** Seconds, where ffprobe told. */
  duration?: number;
  width?: number;
  height?: number;
}

/** What ffprobe tells of a video. */
export type VideoFacts = Pick<VideoDetails, "duration" | "width" | "height">;

/** A video to attach: its file's path (the label) and the URL the server reads it from. */
export interface VideoPart {
  path: string;
  url: string;
}

type Json = Record<string, unknown>;

function isTool(m: unknown): boolean {
  return (m as Json | null)?.role === "tool";
}

/**
 * A Chat Completions payload with each run of tool results that holds watched videos followed by a user message of
 * them, as pi follows a tool result's images; `videos` maps a tool call's id to its video. Undefined when the payload
 * has none of them (the payload itself is not changed).
 */
export function attachVideos(payload: unknown, videos: ReadonlyMap<string, VideoPart>): Json | undefined {
  const messages = (payload as Json | null)?.messages;
  if (!Array.isArray(messages) || videos.size === 0) return undefined;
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
      if (video)
        parts.push(
          { type: "text", text: `Attached video from tool result: ${video.path}` },
          { type: "video_url", video_url: { url: video.url } },
        );
      out.push(messages[i]);
    }
    if (parts.length > 0) {
      out.push({ role: "user", content: parts });
      attached = true;
    }
  }
  return attached ? { ...(payload as Json), messages: out } : undefined;
}

/** Whether a base URL's host is this computer, whose files the server can then read. */
export function isLocalHost(baseUrl: string): boolean {
  let host: string;
  try {
    host = new URL(baseUrl).hostname.toLowerCase().replace(/^\[(.*)\]$/, "$1");
  } catch {
    return false;
  }
  if (host === "localhost" || host.endsWith(".localhost") || host === "::1" || /^127(\.\d+){3}$/.test(host))
    return true;
  if (host === hostname().toLowerCase()) return true;
  return Object.values(networkInterfaces()).some((list) => list?.some((a) => a.address.toLowerCase() === host));
}

function modalitiesOf(entry: Json): string[] | undefined {
  const list = (entry.architecture as Json | undefined)?.input_modalities ?? entry.input_modalities;
  return Array.isArray(list) && list.every((m) => typeof m === "string") ? list : undefined;
}

/**
 * A model's input modalities by its server's model list (`GET <baseUrl>/models`): its entry's
 * `architecture.input_modalities` (Lamina's and OpenRouter's lists) or `input_modalities`. A list that does not name
 * the model but has one chat model (Lamina's, which serves its model under any name) gives that one's. Undefined when
 * the list does not say.
 */
export function inputModalities(list: unknown, modelId: string): string[] | undefined {
  const data = (list as Json | null)?.data;
  if (!Array.isArray(data)) return undefined;
  const entries = data.filter((e): e is Json => typeof e === "object" && e !== null);
  const named = entries.find((e) => e.id === modelId);
  if (named) return modalitiesOf(named);
  const chat = entries.filter((e) => {
    const out = (e.architecture as Json | undefined)?.output_modalities;
    return e.alias_of === undefined && (!Array.isArray(out) || out.includes("text"));
  });
  return chat.length === 1 ? modalitiesOf(chat[0]) : undefined;
}

/** ffprobe's entries for a file whose facts {@link probeFacts} reads (`-show_entries`, with `-of json`). */
export const PROBE_ENTRIES =
  "format=format_name,duration:stream=codec_type,width,height:stream_disposition=attached_pic";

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
  const duration = Number(format?.duration);
  const facts: VideoFacts = {};
  if (Number.isFinite(duration) && duration > 0) facts.duration = duration;
  if (typeof video.width === "number" && typeof video.height === "number") {
    facts.width = video.width;
    facts.height = video.height;
  }
  return facts;
}

function clock(seconds: number): string {
  const s = Math.round(seconds);
  const mmss = `${Math.floor((s % 3600) / 60)}:${String(s % 60).padStart(2, "0")}`;
  return s >= 3600 ? `${Math.floor(s / 3600)}:${mmss.padStart(5, "0")}` : mmss;
}

function megabytes(bytes: number): string {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

/** The tool result's text: the video's facts and where it is shown. */
export function describeVideo(d: VideoDetails, sound: boolean): string {
  const facts = [d.duration === undefined ? "" : clock(d.duration), d.width ? `${d.width}x${d.height}` : ""]
    .filter((f) => f !== "")
    .concat(megabytes(d.size));
  const what = sound ? "it follows in the next message" : "its frames follow in the next message, without the sound";
  return `Video ${d.path} (${facts.join(", ")}): ${what}.`;
}
