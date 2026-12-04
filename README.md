# pi-watch-video

Let models in [pi](https://pi.dev) watch local video files. Ask about a video in plain language and the extension
uses the `watch_video` tool automatically.

With a video-capable [Lamina](https://github.com/eddoursul/Lamina)-compatible model, the model receives the video itself. Other
vision models receive representative frames instead, so the extension also works with models such as Claude and
Inkling 2 Mini.

## Install

```bash
pi install git:github.com/eddoursul/pi-watch-video
```

From a clone, use `pi install ./pi-watch-video`. To try it for one run without installing it:

```bash
pi -e ./pi-watch-video
```

For frame fallback, `ffmpeg` and `ffprobe` (comes with `ffmpeg`) must be available on the `PATH`.

## Use

Ask pi to watch a file and describe what you need:

> Watch `~/Videos/talk.mp4` and list the slides with their timestamps.

> Watch the section from 12:30 to 14:00 and summarize the demonstration.

The tool accepts a file path and optional `start` and `end` times in seconds.

For long videos, first ask for an overview and then ask the model to inspect the relevant sections. With native
video, a short section uses the same visual budget as the full video.

Native video works with Lamina models that advertise video input, including Qwen3.8-Flash-Next, Qwen3.6-35B-A3B,
Qwen3.8-27B, Qwen4-35B-A3B, and Hy4-flash. The extension automatically discovers video support from Lamina.

## What to expect

- A local Lamina server usually reads the video directly from its path. If a remote server cannot reach that path,
  the extension can upload the file once and reuse it for the rest of the session.
- If native video is unavailable, a vision model receives 4 to 16 timestamped frames sampled across the requested
  section. This requires `ffmpeg` and `ffprobe`.
- Videos remain available to later turns in the same conversation, and Lamina can reuse its encoded prompt.
- The model hears audio only when the server reports that it accepts audio. The current Lamina models listed above
  see the video frames without sound.

If the model receives frames instead of the video, the tool result explains why. Common causes are a non-Lamina
server, a model without video input, a file the server cannot access, a rejected upload, or a section too short to
contain enough frames. For large remote files, make the file available to the server through a local or shared path,
or increase the server's upload limit.

If a watched file is moved or changed during the conversation, ask the model to watch it again.

## Development

Run the test suite with `npm test`. Requires Node.js 22.18 or newer.

## License

MIT
