# Knowledge — OneVoiceDemo-clean

> History + tóm tắt tình hình dự án. Cập nhật sau MỖI tác vụ. Không ghi secret.

## Mục tiêu dự án
- OneVoice: hệ thống Speech-to-Speech Translation (S2ST) 100% offline, CPU-first (`vi ↔ en`, mở rộng `zh`/`ko`), nhắm Raspberry Pi 5 / Jetson Orin.
- Tác vụ hiện tại: tìm hiểu codebase, đánh giá 4 công cụ UI (`astrynx`/Astryx, `hallmark`, `21st dev mcp`, `hairline`), lên kế hoạch viết web demo cho module MT.

## Trạng thái hiện tại
- 2026-12-10: Hoàn thành Web Demo **Voice Orb** (auto-active mic kiểu Siri, 2 mode Offline Gipformer / Streaming Zipformer + LA-2, tự phát TTS + metrics `e2s_ms` / `RTF`) + tab `Text MT`. `vite build` pass, `pytest` 6/6 pass, `ruff` pass.

## Quyết định quan trọng
| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-12-09 | Không làm giả lập streaming LA-2 trước mắt (cho Text MT) | User chốt làm bản MT batch trước |
| 2026-12-09 | Deploy chung trong `Dockerfile` + web demo làm mặc định | User yêu cầu |
| 2026-12-09 | Stack: Vite + React + Tailwind + Hairline + FastAPI | Build static nhẹ, 1 container duy nhất |
| 2026-12-10 | Main screen = Voice Orb (WebSocket `/ws/s2st` + Web Audio API 16kHz) | Gradio mic không nhận; user cần Siri-like auto-active mic + 2 mode |

## Việc tiếp theo
- [ ] Chạy local và test mic thật trên trình duyệt tại `http://localhost:7860`

## Lịch sử phiên
### 2026-12-10
- Sửa bug `"no vad component named 'silero'"` trong `src/onevoice/web_s2st.py`: thêm `_register_components()` để import `gipformer_asr`, `language_router_tts`, `piper_tts`, `silero_vad`, `t5_mt` trước khi gọi `build(...)`. Thêm test registry (`pytest` 7/7 pass, `ruff` pass) và smoke test load `S2STPool.get_components('offline', 'vi', 'en')` thành công.
- Thêm `src/onevoice/web_s2st.py` (`S2STPool`, `S2STSession` hỗ trợ `offline` Gipformer và `streaming` Zipformer + LA-2; sửa lỗi `tev.pcm` cho `TtsEvent`) và WebSocket `/ws/s2st` vào `scripts/mt_web_app.py`.
- Tạo `web/src/components/VoiceOrbView.tsx` (auto-active mic, Siri-style RMS bounce + equalizer, live transcript dưới mic, auto-play TTS WAV, metrics `e2s_ms`, `RTF`, `ASR/MT/TTS ms`).
- Cập nhật `web/src/App.tsx` (Dark Studio `#090B0E`, tab `Voice Orb` mặc định + `Text MT`), `web/vite.config.ts` (proxy `/ws`), `tests/test_mt_web_app.py` (6/6 pass).
- Cài `sherpa-onnx`, `piper-tts`, `silero-vad` vào `.venv`; `npm run build` pass, `pytest` 6/6 pass, `ruff check` pass.

### 2026-12-09
- Khảo sát codebase + tra cứu `astryx`, `hallmark`, `21st.dev/mcp`, `hairlineui.com`.
- Kiểm tra `../OneVoiceDemo/models/`: có sẵn `envit5-ct2-int8`, `envit5-ct2-float32`; `~/.cache/huggingface/hub/` có sẵn `VietAI/envit5-translation`.
- Tạo `scripts/mt_web_app.py`, `tests/test_mt_web_app.py`, `web/`, cập nhật `pyproject.toml`, `uv.lock`, `Dockerfile`, `.dockerignore`.
- Chạy `npm run build` (`web/dist`), `pytest tests/test_mt_web_app.py` (5/5 pass), `ruff check` (pass), smoke test `EnViT5 CT2 int8` (`300.22 ms`).
