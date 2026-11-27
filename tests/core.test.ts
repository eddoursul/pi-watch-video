import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { attachVideos, describeVideo, inputModalities, isLocalHost, probeFacts, type VideoPart } from "../core.ts";

const video = (path: string): VideoPart => ({ path, url: `file:///${path}` });

describe("attachVideos", () => {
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
    const out = attachVideos(payload, videos);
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

  it("leaves a payload without the videos' tool results alone", () => {
    assert.equal(attachVideos(payload, new Map([["x", video("X.mp4")]])), undefined);
    assert.equal(attachVideos(payload, new Map()), undefined);
    assert.equal(attachVideos({ contents: [] }, new Map([["a", video("A.mp4")]])), undefined);
    assert.equal(attachVideos(undefined, new Map([["a", video("A.mp4")]])), undefined);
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

describe("probeFacts", () => {
  it("reads the first video stream that is not a cover picture", () => {
    const probe = {
      streams: [
        { codec_type: "audio" },
        { codec_type: "video", width: 300, height: 300, disposition: { attached_pic: 1 } },
        { codec_type: "video", width: 1280, height: 720, disposition: { attached_pic: 0 } },
      ],
      format: { duration: "172.413000" },
    };
    assert.deepEqual(probeFacts(probe), { duration: 172.413, width: 1280, height: 720 });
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
});
