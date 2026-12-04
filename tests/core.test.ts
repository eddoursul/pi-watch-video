import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, describe, it } from "node:test";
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
  isSharePath,
  isVideoApi,
  mediaPathOf,
  mediaUrl,
  modelsUrl,
  probeFacts,
  sharedPath,
  sharesOf,
  type Uploads,
  uploadedUrl,
  type VideoPart,
} from "../core.ts";

const video = (path: string): VideoPart => ({ path, url: `file:///${path}` });

describe("attachVideos, Chat Completions", () => {
  const payload = {
    model: "m",
    stream: true,
    messages: [
      { role: "system", content: "s" },
      { role: "user", content: "watch both" },
      { role: "assistant", content: null, tool_calls: [{ id: "a" }, { id: "b" }, { id: "c" }] },
      { role: "tool", tool_call_id: "a", content: "Video A" },
      { role: "tool", tool_call_id: "b", content: "other" },
      { role: "tool", tool_call_id: "c", content: "Video C" },
      { role: "assistant", content: null, tool_calls: [{ id: "d" }] },
      { role: "tool", tool_call_id: "d", content: "Video D" },
      { role: "assistant", content: "done" },
    ],
  };

  it("follows each run of tool results with one user message of its videos", () => {
    const videos = new Map([
      ["a", video("A.mp4")],
      ["c", video("C.mkv")],
      ["d", video("D.mov")],
    ]);
    const out = attachVideos(payload, videos, "openai-completions");
    assert.ok(out);
    const roles = (out.messages as { role: string }[]).map((m) => m.role);
    const expected = ["system", "user", "assistant", "tool", "tool", "tool", "user", "assistant", "tool", "user"];
    assert.deepEqual(roles, [...expected, "assistant"]);
    assert.deepEqual((out.messages as unknown[])[6], {
      role: "user",
      content: [
        { type: "text", text: "Attached video from tool result: A.mp4" },
        { type: "video_url", video_url: { url: "file:///A.mp4" } },
        { type: "text", text: "Attached video from tool result: C.mkv" },
        { type: "video_url", video_url: { url: "file:///C.mkv" } },
      ],
    });
    assert.equal(out.model, "m");
    assert.equal(out.stream, true);
    assert.equal(payload.messages.length, 9, "the payload itself is not changed");
  });

  it("gives a part by video_start and video_end, in either API", () => {
    const part = new Map([["d", { ...video("D.mov"), start: 750, end: 840 }]]);
    const chat = attachVideos(payload, part, "openai-completions");
    assert.deepEqual((chat?.messages as { content: unknown[] }[])[8].content[1], {
      type: "video_url",
      video_url: { url: "file:///D.mov" },
      video_start: 750,
      video_end: 840,
    });
    const anthropic = {
      model: "m",
      messages: [{ role: "user", content: [{ type: "tool_result", tool_use_id: "d", content: "Video D" }] }],
    };
    const blocks = (attachVideos(anthropic, new Map([["d", { ...video("D.mov"), start: 10 }]]), "anthropic-messages")
      ?.messages as { content: unknown[] }[])[0].content;
    assert.deepEqual(blocks[2], { type: "video", source: { type: "url", url: "file:///D.mov" }, video_start: 10 });
  });

  it("leaves a payload without the videos' tool results alone", () => {
    assert.equal(attachVideos(payload, new Map([["x", video("X.mp4")]]), "openai-completions"), undefined);
    assert.equal(attachVideos(payload, new Map(), "openai-completions"), undefined);
    assert.equal(attachVideos({ contents: [] }, new Map([["a", video("A.mp4")]]), "openai-completions"), undefined);
    assert.equal(attachVideos(undefined, new Map([["a", video("A.mp4")]]), "openai-completions"), undefined);
  });
});

describe("attachVideos, Anthropic Messages", () => {
  const results = {
    role: "user",
    content: [
      { type: "tool_result", tool_use_id: "a", content: "Video A", is_error: false },
      { type: "tool_result", tool_use_id: "b", content: [{ type: "text", text: "other" }], is_error: false },
      { type: "tool_result", tool_use_id: "call_c_7", content: "Video C", is_error: false, cache_control: {} },
    ],
  };
  const payload = {
    model: "m",
    system: [{ type: "text", text: "s" }],
    messages: [
      { role: "user", content: "watch both" },
      { role: "assistant", content: [{ type: "tool_use", id: "a" }, { type: "tool_use", id: "b" }] },
      results,
      { role: "assistant", content: [{ type: "text", text: "done" }] },
      { role: "user", content: "and?" },
    ],
  };

  it("follows the tool results with the videos in their user message", () => {
    const videos = new Map([
      ["a", video("A.mp4")],
      ["call|c.7", video("C.mkv")], // a pi id that Anthropic's characters change
    ]);
    const out = attachVideos(payload, videos, "anthropic-messages");
    assert.ok(out);
    const messages = out.messages as { role: string; content: unknown }[];
    assert.equal(messages.length, 5);
    assert.deepEqual(messages[2], {
      role: "user",
      content: [
        ...results.content,
        { type: "text", text: "Attached video from tool result: A.mp4" },
        { type: "video", source: { type: "url", url: "file:///A.mp4" } },
        { type: "text", text: "Attached video from tool result: C.mkv" },
        { type: "video", source: { type: "url", url: "file:///C.mkv" } },
      ],
    });
    assert.equal(messages[4], payload.messages[4]);
    assert.equal(out.system, payload.system);
    assert.equal(results.content.length, 3, "the payload itself is not changed");
  });

  it("leaves a payload without the videos' tool results alone", () => {
    const a = new Map([["a", video("A.mp4")]]);
    assert.equal(attachVideos(payload, new Map([["x", video("X.mp4")]]), "anthropic-messages"), undefined);
    assert.equal(attachVideos({ messages: [{ role: "user", content: "hi" }] }, a, "anthropic-messages"), undefined);
  });
});

describe("the APIs", () => {
  it("knows which get videos", () => {
    assert.equal(isVideoApi("openai-completions"), true);
    assert.equal(isVideoApi("anthropic-messages"), true);
    assert.equal(isVideoApi("openai-responses"), false);
  });

  it("finds the model list", () => {
    assert.equal(modelsUrl("http://127.0.0.1:8082/v1/", "openai-completions"), "http://127.0.0.1:8082/v1/models");
    assert.equal(modelsUrl("http://127.0.0.1:8082", "anthropic-messages"), "http://127.0.0.1:8082/v1/models");
  });

  it("finds the server's health at its root", () => {
    assert.equal(healthUrl("http://127.0.0.1:8082/v1/", "openai-completions"), "http://127.0.0.1:8082/health");
    assert.equal(healthUrl("http://127.0.0.1:8082/v1", "openai-completions"), "http://127.0.0.1:8082/health");
    assert.equal(healthUrl("http://host/lamina/v1", "openai-completions"), "http://host/lamina/health");
    assert.equal(healthUrl("http://127.0.0.1:8082", "anthropic-messages"), "http://127.0.0.1:8082/health");
  });
});

describe("isLaminaHealth", () => {
  it("knows Lamina by its health, and no other server", () => {
    assert.equal(isLaminaHealth({ status: "ok", images: true, videos: true, service: "lamina" }), true);
    assert.equal(isLaminaHealth({ status: "ok" }), false);   // mainline llama.cpp
    assert.equal(isLaminaHealth({ service: "Lamina" }), false);
    assert.equal(isLaminaHealth(""), false);   // vLLM: an empty 200
    assert.equal(isLaminaHealth(null), false);
    assert.equal(isLaminaHealth([{ service: "lamina" }]), false);
  });
});

describe("inputModalities", () => {
  const lamina = {
    object: "list",
    data: [
      { id: "qwen3.6", architecture: { input_modalities: ["text", "image", "video"], output_modalities: ["text"] } },
      { id: "alias", alias_of: "qwen3.6", architecture: { input_modalities: ["text", "image", "video"] } },
      { id: "qwen-image", architecture: { input_modalities: ["text"], output_modalities: ["image"] } },
    ],
  };

  it("reads the model's entry", () => {
    assert.deepEqual(inputModalities(lamina, "qwen3.6"), ["text", "image", "video"]);
    assert.deepEqual(inputModalities(lamina, "qwen-image"), ["text"]);
    assert.deepEqual(inputModalities({ data: [{ id: "m", input_modalities: ["text"] }] }, "m"), ["text"]);
  });

  it("takes a server's one chat model for a name it does not list", () => {
    assert.deepEqual(inputModalities(lamina, "another-name"), ["text", "image", "video"]);
  });

  it("does not guess", () => {
    const two = { data: [{ id: "a", input_modalities: ["text"] }, { id: "b", input_modalities: ["video"] }] };
    assert.equal(inputModalities(two, "c"), undefined);
    assert.equal(inputModalities({ data: [{ id: "m" }] }, "m"), undefined);
    assert.equal(inputModalities({ data: [{ id: "m", input_modalities: "video" }] }, "m"), undefined);
    assert.equal(inputModalities({ error: "no" }, "m"), undefined);
    assert.equal(inputModalities(null, "m"), undefined);
  });
});

describe("mediaPathOf", () => {
  it("reads the model's meta.media_path, none where the list names none", () => {
    const list = (meta: unknown) => ({ data: [{ id: "m", meta, architecture: { input_modalities: ["text"] } }] });
    assert.equal(mediaPathOf(list({ n_ctx: 8, media_path: "/srv/media" }), "m"), "/srv/media");
    assert.equal(mediaPathOf(list({ n_ctx: 8, media_path: "/srv/media" }), "another-name"), "/srv/media");
    assert.equal(mediaPathOf(list({ n_ctx: 8 }), "m"), undefined);
    assert.equal(mediaPathOf(list({ media_path: "" }), "m"), "");   // (a server that reads no file it is named)
    assert.equal(mediaPathOf(list(undefined), "m"), undefined);
    assert.equal(mediaPathOf(null, "m"), undefined);
  });
});

describe("inMediaPath", () => {
  it("takes any path for /", () => {
    assert.ok(inMediaPath("/etc/x.mkv", "/", false));
    assert.ok(inMediaPath("E:\\Films\\x.mkv", "/", true));
    assert.ok(inMediaPath("\\\\nas\\v\\x.mkv", "\\", true));
  });

  it("takes a folder's files and its subfolders' alone", () => {
    assert.ok(inMediaPath("/srv/media/x.mkv", "/srv/media", false));
    assert.ok(inMediaPath("/srv/media/a/b/x.mkv", "/srv/media/", false));
    assert.ok(inMediaPath("/srv/media/..x.mkv", "/srv/media", false));
    assert.ok(inMediaPath("/srv/media/a/../x.mkv", "/srv/media", false));
    assert.ok(!inMediaPath("/srv/media/../x.mkv", "/srv/media", false));
    assert.ok(!inMediaPath("/srv/media2/x.mkv", "/srv/media", false));
    assert.ok(!inMediaPath("/srv/Media/x.mkv", "/srv/media", false));
    assert.ok(!inMediaPath("/srv/media", "/srv/media", false));
    assert.ok(!inMediaPath("x.mkv", "/srv/media", false));
    assert.ok(!inMediaPath("/srv/media/x.mkv", "", false));   // none
    assert.ok(!inMediaPath("E:\\x.mkv", "", true));
  });

  it("compares without case on Windows, drives and shares as they are", () => {
    assert.ok(inMediaPath("e:\\films\\Short\\x.mkv", "E:\\Films", true));
    assert.ok(inMediaPath("E:/Films/x.mkv", "E:\\Films\\", true));
    assert.ok(inMediaPath("D:\\x.mkv", "D:\\", true));
    assert.ok(!inMediaPath("D:\\Films\\x.mkv", "E:\\Films", true));
    assert.ok(inMediaPath("\\\\nas\\video\\x.mkv", "\\\\NAS\\Video", true));
    assert.ok(!inMediaPath("\\\\nas\\other\\x.mkv", "\\\\nas\\video", true));
  });
});

describe("isLocalHost", () => {
  it("knows this computer's names", () => {
    for (const url of ["http://127.0.0.1:8082/v1", "http://LOCALHOST:1/v1", "http://[::1]:8082/v1", "http://127.1.2.3"])
      assert.equal(isLocalHost(url), true, url);
  });

  it("refuses others", () => {
    for (const url of ["https://api.openai.com/v1", "http://192.0.2.1:8082/v1", "not a url"])
      assert.equal(isLocalHost(url), false, url);
  });
});

describe("network shares", () => {
  const shares = sharesOf(
    {
      shares: [
        { Name: "Media", Path: "E:\\Collections.Media" },
        { Name: "Films", Path: "E:\\Collections.Media\\Short Films" },
        { Name: "E", Path: "E:\\" },
        { Name: "Empty", Path: "" },
      ],
      drives: [{ DeviceID: "Z:", ProviderName: "\\\\nas\\video" }, { DeviceID: "Y:", ProviderName: "" }],
    },
    "this-pc",
  );

  it("reads PowerShell's shared folders and mapped drives", () => {
    assert.deepEqual(shares, [
      { path: "E:\\Collections.Media", unc: "\\\\this-pc\\Media" },
      { path: "E:\\Collections.Media\\Short Films", unc: "\\\\this-pc\\Films" },
      { path: "E:\\", unc: "\\\\this-pc\\E" },
      { path: "Z:\\", unc: "\\\\nas\\video" },
    ]);
    assert.deepEqual(sharesOf({}, "pc"), []);
    assert.deepEqual(sharesOf({ shares: { Name: "x" } }, "pc"), []);
  });

  it("knows a share's path from a device's", () => {
    for (const p of ["\\\\nas\\video\\a.mkv", "//nas/video/a.mkv", "\\\\192.168.1.20\\E$\\a.mkv"])
      assert.equal(isSharePath(p), true, p);
    for (const p of ["\\\\.\\pipe\\x", "\\\\?\\C:\\a.mkv", "E:\\a.mkv", "/home/a.mkv", "\\\\nas", "\\\\nas\\"])
      assert.equal(isSharePath(p), false, p);
  });

  it("gives a file the path of the deepest share that holds it", () => {
    const cases: [string, string | undefined][] = [
      ["E:\\Collections.Media\\Short Films\\Duet\\a.mkv", "\\\\this-pc\\Films\\Duet\\a.mkv"],
      ["e:/collections.media/short films/a.mkv", "\\\\this-pc\\Films\\a.mkv"],
      ["E:\\Collections.Media\\Other\\a.mkv", "\\\\this-pc\\Media\\Other\\a.mkv"],
      ["E:\\Collections.Media2\\a.mkv", "\\\\this-pc\\E\\Collections.Media2\\a.mkv"],
      ["Z:\\films\\a.mkv", "\\\\nas\\video\\films\\a.mkv"],
      ["\\\\nas\\other\\a.mkv", "\\\\nas\\other\\a.mkv"],
      ["D:\\Videos\\a.mkv", undefined],
    ];
    for (const [file, unc] of cases) assert.equal(sharedPath(file, shares), unc, file);
    assert.equal(sharedPath("E:\\Collections.Media2\\a.mkv", shares.slice(0, 2)), undefined);
  });
});

describe("probeFacts", () => {
  it("reads the first video stream that is not a cover picture", () => {
    const probe: { streams: Record<string, unknown>[]; format: Record<string, unknown> } = {
      streams: [
        { codec_type: "audio" },
        { codec_type: "video", width: 300, height: 300, disposition: { attached_pic: 1 } },
        { codec_type: "video", width: 1280, height: 720, disposition: { attached_pic: 0 } },
      ],
      format: { duration: "172.413000" },
    };
    assert.deepEqual(probeFacts(probe), { duration: 172.413, width: 1280, height: 720 });
    probe.streams[2] = { ...probe.streams[2], start_time: "0.080000" };
    assert.deepEqual(probeFacts(probe), { duration: 172.413, width: 1280, height: 720, offset: 0.08 });
    probe.streams[2] = { ...probe.streams[2], start_time: "0.000000" };
    assert.deepEqual(probeFacts(probe), { duration: 172.413, width: 1280, height: 720 });
  });

  it("gives the stream's offset from the file's start, which ffmpeg's -ss counts from", () => {
    // a TS file whose clock starts at 1001.38 s (its audio's), its video 0.023 s later
    const ts = {
      streams: [{ codec_type: "video", width: 640, height: 480, start_time: "1001.400000" }],
      format: { format_name: "mpegts", duration: "20.023222", start_time: "1001.376778" },
    };
    const facts = probeFacts(ts) as { offset: number };
    assert.ok(Math.abs(facts.offset - 0.023222) < 1e-9, String(facts.offset));
    ts.streams[0].start_time = "N/A";
    assert.equal((probeFacts(ts) as { offset?: number }).offset, undefined);
    ts.format.start_time = "N/A";   // (no file start: the stream's own)
    ts.streams[0].start_time = "0.080000";
    assert.equal((probeFacts(ts) as { offset?: number }).offset, 0.08);
  });

  it("names a file without video", () => {
    const cover = { streams: [{ codec_type: "audio" }, { codec_type: "video", disposition: { attached_pic: 1 } }] };
    assert.equal(probeFacts(cover), "it has no video stream");
    assert.equal(probeFacts({ streams: [] }), "it has no video stream");
    assert.equal(probeFacts({}), "it has no video stream");
  });

  it("names a picture", () => {
    for (const format_name of ["image2", "png_pipe", "webp_pipe"]) {
      const picture = { streams: [{ codec_type: "video", width: 92, height: 131 }], format: { format_name } };
      assert.equal(probeFacts(picture), "it is a picture (read shows pictures)", format_name);
    }
    const mp4 = { streams: [{ codec_type: "video" }], format: { format_name: "mov,mp4,m4a,3gp,3g2,mj2" } };
    assert.deepEqual(probeFacts(mp4), {});
  });

  it("takes the video stream's length, the file's where the stream gives none", () => {
    // an MP4 whose audio outlasts its video: frames past 10 s are none
    const mp4 = { streams: [{ codec_type: "video", duration: "10.000000" }, { codec_type: "audio", duration: "20" }],
      format: { duration: "20.000000" } };
    assert.equal((probeFacts(mp4) as { duration: number }).duration, 10);
    mp4.streams[0].duration = "N/A";   // (a Matroska stream's)
    assert.equal((probeFacts(mp4) as { duration: number }).duration, 20);
  });

  it("leaves out what ffprobe does not give", () => {
    assert.deepEqual(probeFacts({ streams: [{ codec_type: "video" }], format: { duration: "N/A" } }), {});
  });
});

describe("describeVideo", () => {
  it("gives the video's length, frame size and file size", () => {
    const d = { path: "D:/v.mkv", size: 64_136_069, mtimeMs: 1, duration: 172.4, width: 1280, height: 720 };
    assert.equal(
      describeVideo(d, false),
      "Video D:/v.mkv (2:52, 1280x720, 64.1 MB): its frames follow in the next message, without the sound.",
    );
    assert.equal(
      describeVideo({ ...d, duration: 3725 }, true),
      "Video D:/v.mkv (1:02:05, 1280x720, 64.1 MB): it follows in the next message.",
    );
    assert.equal(describeVideo({ path: "v.ts", size: 900, mtimeMs: 1 }, false).split(":")[0], "Video v.ts (1 kB)");
  });

  it("names the part watched", () => {
    const d = { path: "v.mkv", size: 2e6, mtimeMs: 1, duration: 3725, start: 750, end: 840 };
    assert.equal(
      describeVideo(d, false),
      "Video v.mkv (1:02:05, 2.0 MB), its part from 12:30 to 14:00: its frames follow in the next message, without " +
        "the sound.",
    );
    assert.match(describeVideo({ ...d, end: undefined }, false), /its part from 12:30 to the end:/);
    assert.match(describeVideo({ ...d, start: undefined }, false), /its part from 0:00 to 14:00:/);
  });
});

describe("frames as pictures", () => {
  it("takes the middles of equal pieces, one every 5 seconds, 4 to 16", () => {
    assert.deepEqual(frameTimes(60, 80), [62.5, 67.5, 72.5, 77.5]);
    assert.deepEqual(frameTimes(0, 6), [0.75, 2.25, 3.75, 5.25]);
    const film = frameTimes(0, 222.865);
    assert.equal(film.length, 16);
    assert.ok(Math.abs(film[0] - 222.865 / 32) < 1e-9 && Math.abs(film[15] - (222.865 * 31) / 32) < 1e-9);
    assert.equal(frameTimes(0, 42).length, 9);
  });

  it("says what the pictures are and when", () => {
    const d = { path: "v.mkv", size: 2e6, mtimeMs: 1, duration: 80, frames: [62.5, 67.5, 72.5, 77.5], start: 60 };
    assert.equal(
      describeFrames(d, "the model takes no video"),
      "Video v.mkv (1:20, 2.0 MB), its part from 1:00 to the end: the model takes no video, so 4 of its frames " +
        "follow as pictures, in order, at 1:03, 1:08, 1:13, 1:18 (without the sound). Watch a shorter part, with " +
        "start and end, to see more of it.",
    );
    assert.equal(clock(59.4), "0:59");
    assert.equal(clock(3600), "1:00:00");
  });
});

describe("uploads", () => {
  // a server that keeps uploads as Lamina does: POST <url> answers an id, GET <url>/<id> whether it still has it
  const kept = new Map<string, number>();
  const seen: string[] = [];
  let url = "";
  let dir = "";
  const server = createServer((req, res) => {
    seen.push(`${req.method} ${req.url} ${req.headers.authorization ?? ""}`);
    if (req.method === "POST" && req.url === "/v1/media") {
      let n = 0;
      req.on("data", (b: Buffer) => (n += b.length));
      req.on("end", () => {
        const id = `id${kept.size}`;
        kept.set(id, n);
        res.end(JSON.stringify({ id, object: "media", url: `lamina-media:${id}`, bytes: n }));
      });
      return;
    }
    const id = req.url?.match(/^\/v1\/media\/(\w+)$/)?.[1];
    res.statusCode = id && kept.has(id) ? 200 : 404;
    res.end(JSON.stringify(res.statusCode === 200 ? { id } : { error: { message: "not here" } }));
  });
  before(async () => {
    await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
    url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/media`;
    dir = mkdtempSync(join(tmpdir(), "pwv-"));
  });
  after(() => {
    server.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it("names the media URL of either API", () => {
    assert.equal(mediaUrl("http://h:8082/v1/", "openai-completions"), "http://h:8082/v1/media");
    assert.equal(mediaUrl("http://h:8082", "anthropic-messages"), "http://h:8082/v1/media");
  });

  it("sends a file once, checks it before naming it again, and sends it again where the server lost it", async () => {
    const path = join(dir, "v.mkv");
    writeFileSync(path, Buffer.alloc(1000, 7));
    const file = { path, size: 1000, mtimeMs: 5 };
    const uploads: Uploads = new Map();
    const auth = { Authorization: "Bearer k" };
    assert.deepEqual(await uploadedUrl(url, file, auth, uploads), { url: "lamina-media:id0" });
    assert.equal(kept.get("id0"), 1000);
    assert.deepEqual(await uploadedUrl(url, file, auth, uploads), { url: "lamina-media:id0" });
    assert.deepEqual(seen, ["POST /v1/media Bearer k", "GET /v1/media/id0 Bearer k"]);
    kept.clear();   // the server restarted
    assert.deepEqual(await uploadedUrl(url, file, auth, uploads), { url: "lamina-media:id0" });
    assert.deepEqual(seen.slice(2), ["GET /v1/media/id0 Bearer k", "POST /v1/media Bearer k"]);
    // the same path changed: another upload
    assert.deepEqual(await uploadedUrl(url, { ...file, mtimeMs: 6 }, auth, uploads), { url: "lamina-media:id1" });
  });

  it("says why where the server takes no uploads, and does not send a file it refused again", async () => {
    const path = join(dir, "w.mkv");
    writeFileSync(path, "x");
    const file = { path, size: 1, mtimeMs: 1 };
    const nothing = url.replace("/media", "/nothing");
    const uploads: Uploads = new Map();
    const sent = () => seen.filter((s) => s.startsWith("POST /v1/nothing")).length;
    const why = await uploadedUrl(nothing, file, {}, uploads);
    assert.equal(typeof why, "string");
    assert.match(why as string, /was answered 404: not here$/);
    assert.equal(await uploadedUrl(nothing, file, {}, uploads), why);
    assert.equal(sent(), 1, "a refused file is not sent again");
    assert.equal(await uploadedUrl(nothing, file, {}, uploads, undefined, true), why);
    assert.equal(sent(), 2, "a new watch sends it again");
    const gone = await uploadedUrl(url, { path: join(dir, "none.mkv"), size: 1, mtimeMs: 1 }, {}, new Map());
    assert.match(gone as string, /failed: /);
  });
});
