# pi-watch-video

A [pi](https://pi.dev) extension: the `watch_video` tool shows a video file on this computer to the model, for
the models a [Lamina](https://github.com/eddoursul/Lamina) server runs that read video: Qwen3.8-Flash-Next,
Qwen3.6-35B-A3B, Qwen3.8-27B and Hy4-flash. Any other model that reads pictures gets the video's frames.

pi's messages carry text and pictures only, and its `read` tool reads a video as text. This extension sends a video
as the server takes it: a `video_url` part in a Chat Completions request, a `video` block in an Anthropic Messages
one. Either holds a `file://` URL in place of the file's bytes: the server reads the file itself, from this
computer's disk or a network share, so a video of any size costs a path in each request, and the session keeps
only the path. A Lamina server that cannot reach the file (on another computer, in WSL or a container) gets it
uploaded once and is sent its reference after that. The server says which way it reads the file before the
extension takes one, so a video it would refuse never reaches a request.

## Install

```bash
pi install git:github.com/eddoursul/pi-watch-video
```

Or from a clone: `pi install ./pi-watch-video`; for one run, `pi -e ./pi-watch-video`. Tested with pi 1.3.0.

## Use

Ask about a video ("Watch ~/Videos/talk.mp4 and list the slides with their times"). The model calls `watch_video`
with the path. The result gives the video's length, frame size and file size, and the video follows in the next
message. Later turns of the conversation show it again; Lamina keeps the video encoded, so the next turn reads only
the new text.

`start` and `end` (seconds) watch a part. A model's budget for a video is the same for a part as for the whole (about
12,300 tokens with Lamina's Qwen models), so a short part's frames are larger and closer together: an hour-long talk
watched whole gives frames too small to read slides, a two-minute part of it three times the pixels a frame. The
model can watch the whole first, then the parts that matter.

## Models that take pictures but no video

A model that cannot be shown the video but reads pictures (`"input": ["text", "image"]`) gets frames of it instead:
one every 5 seconds of the part, 4 to 16, each at most 768 pixels a side, in the tool's result with their times.
Claude, Inkling 2 Mini and any other vision model so watch too, and so does a video model whose server is not
Lamina, cannot reach the file, or refuses the video (a part it holds under two frames of). pi sends the pictures as
it sends any tool result's, and keeps them in the session. It takes ffmpeg and ffprobe on the PATH.

## What the model needs to be shown the video

The tool shows the video itself only when all of these hold. Otherwise it shows its frames as pictures, as above, or
fails, and the model sees why.

- The model's provider has `"api": "openai-completions"` or `"api": "anthropic-messages"` in `models.json`.
- The server can reach the file, by one of these ways, each asked of the server before it is taken (Lamina's `POST
  /v1/media/check`: the video and its part planned as a request plans them, the size of the file it would read in
  the answer):
  - the file's own path: a server on this computer, or one that sees the same path (a mount at the same place); the
    file it reads there must be the same size, so a server in WSL or a container that has another file there, or
    none, takes the next way;
  - a network share's path: the video's own when it is one (`\\nas\video\talk.mp4`), else, on Windows, the path
    through this computer's shared folder or mapped drive that holds the file (`E:\Films\talk.mp4` in a folder
    shared as `Films` is `\\this-pc\Films\talk.mp4`). The share must let the server's account read it. Lamina
    reads shares on Windows; on Linux it refuses a share's path (a share mounted there has a local path, which this
    extension does not know);
  - an upload: the file sent to the server once (Lamina's `POST /v1/media`, up to its request limit, 256 MiB by
    default) and named by the reference the server answers (`lamina-media:<id>`) in each request after that, sent
    again where the server no longer has it (it restarted, or later uploads took its room). A file the server
    refused (over its limit) is not sent again in the session until the model watches it again.

  Lamina reads a path only where its `--media-path` holds it, when it names a folder; without one, any file while
  it listens on its computer alone, none when it listens beyond it. A refusal of the video itself (a part past its
  end, a part under two frames) holds for every way: the model gets frames, with the server's reason.
- The server's model list gives the model `video` among its `architecture.input_modalities` (or
  `input_modalities`). The list is `GET <baseUrl>/models`, or `<baseUrl>/v1/models` for Anthropic Messages, whose
  base URL has no `/v1`. pi's `models.json` cannot say it: a model's `input` takes only `text` and `image`. Lamina
  lists `video` for the models above when its image encoder and ffmpeg are set up. A list of one model is that model
  under any name, as Lamina serves it.
- The server is Lamina: its `GET /health` (at the base URL without `/v1`) answers `"service": "lamina"`. Only a
  server whose list gives `video` is asked. What the extension sends is in Lamina's terms: its check, a `file://`
  URL of any file it reads, a share's path, an upload's reference, a part's `video_start` and `video_end`, an
  Anthropic `video` block. Another server that lists video reads these otherwise or not at all (mainline llama.cpp
  reads a `file://` URL only with its `--media-path`, as a path inside that folder, keeps no uploads and ignores a
  part's keys), so its models get frames. A Lamina without the check (older than December 2026) is taken as one
  that cannot be shown the video.

A Lamina model in `models.json`, through either API (`"reasoning": true` lets pi turn its thinking off):

```json
{
  "providers": {
    "lamina": {
      "baseUrl": "http://127.0.0.1:8082/v1",
      "api": "openai-completions",
      "apiKey": "lamina",
      "models": [{ "id": "qwen3.8-flash-next", "input": ["text", "image"], "reasoning": true }]
    },
    "lamina-anthropic": {
      "baseUrl": "http://127.0.0.1:8082",
      "api": "anthropic-messages",
      "apiKey": "lamina",
      "models": [{ "id": "qwen3.8-flash-next", "input": ["text", "image"], "reasoning": true }]
    }
  }
}
```

## How it works

- `watch_video` checks the file with ffprobe: it must hold a video stream and not be a picture. Without ffprobe on
  the PATH, a video's file extension is enough. Then it checks the model as above. Its result is text; the result's
  details keep the file's path, size and modification time.
- Before each request, the extension checks the model (its server's list and health, asked again: a server started
  again may read otherwise), the file (unchanged since it was watched) and the way the server reads it (its check
  again), and attaches the video after the tool's result, labelled with its file, as pi attaches a tool result's
  pictures:
  - Chat Completions: a user message after the tool results, with
    `{"type": "video_url", "video_url": {"url": "file:///..."}}`.
  - Anthropic Messages: after the `tool_result` blocks of their user message,
    `{"type": "video", "source": {"type": "url", "url": "file:///..."}}`.

  An uploaded video's URL is its reference, `lamina-media:<id>`, in place of the `file://` one.

  A part adds `"video_start"` and `"video_end"` (seconds, the keys of Qwen's `qwen-vl-utils`) beside the part's
  `"type"`. Lamina reads the two shapes alike: the tool results, then a user message with the video. Every request
  carries every video still in the conversation, the same each time, so the server's prompt cache holds.
- Frames as pictures are taken by ffmpeg at the middles of equal pieces of the part, as JPEG, each sought from the
  file's start time with the video stream's offset from it added (a TS file's clock starts hours in); a TS or
  MPEG-PS file's 20 s earlier and cut by its own timestamps, since ffmpeg's seek there lands on the next keyframe.
  They are the tool result's own pictures, which the requests carry as they are.
- A video that cannot be shown now is left out, with a note in its tool result saying why. That happens when the
  model is another one (or its server is not Lamina), the file is gone or has changed since it was watched, or the
  server reads it by no way (no path or share it reads, and an upload it refuses: a file over its limit).
- The result tells the model whether it hears the sound: only if the server's list has `audio` among the model's
  input modalities. Lamina's models see the frames alone.
- This computer's shared folders (not the administrative `C$` ones) and mapped drives come from Windows PowerShell
  (`Get-CimInstance Win32_Share`, `Win32_MappedLogicalDisk`), asked once a session, only where the server does not
  read the file's own path.

## Development

`npm test` runs the tests of `core.ts`, the part that runs without pi (Node.js 22.18 or newer runs the TypeScript
directly).

## License

MIT
