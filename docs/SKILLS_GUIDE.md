# Hướng dẫn chọn & sử dụng Skills

Tài liệu tổng hợp các bộ skill đang cài trên máy (`~/.agents/skills/` từ `wondelai/skills`, `~/.gemini/config/skills/`, `~/.gemini/config/plugins/`, và `builtin`) cùng tình huống nên gọi từng nhóm.

---

## 1. Cách gọi Skill
- **Tự động**: Agent tự đọc `SKILL.md` khi yêu cầu của bạn khớp mô tả của skill.
- **Chủ động (khuyên dùng khi cần đúng phương pháp)**: Gọi thẳng tên skill trong prompt, ví dụ:
  - *"Dùng skill `refactoring-ui` để audit lại layout màn hình này."*
  - *"Áp dụng `systematic-debugging` để tìm nguyên nhân lỗi WebSocket."*
  - *"Chạy `create-app` để đi từng bước từ ý tưởng đến MVP."*

---

## 2. Quy trình Code & Kỹ thuật phần mềm

| Khi nào cần | Skill nên gọi | Ghi chú ngắn |
|---|---|---|
| Bắt đầu tính năng mới / chưa rõ thiết kế | `brainstorming` → `writing-plans` (hoặc `make-plan`) | Bắt buộc cho task phức tạp trước khi code |
| Có spec / ticket sẵn muốn lên plan & tách task | `planning-from-spec` → `generating-tasks` → `reviewing-plan` | Chuỗi SDLC chuẩn TDD |
| Chọn công nghệ / thiết kế hệ thống / database | `architecture`, `system-design`, `ddia-systems`, `domain-driven-design` | Phân tích trade-off, ADR, bounded context |
| Viết code sạch, tối giản, tránh over-engineering | `karpathy-guidelines` *(luôn bật)*, `ponytail` *(luôn bật)*, `clean-code`, `clean-architecture`, `software-design-philosophy`, `pragmatic-programmer` | Giữ module sâu, thay đổi tối thiểu |
| Refactor code cũ / code chưa có test | `refactoring-patterns`, `working-with-legacy-code`, `remove-technical-debt`, `improve-code-quality` | Thêm test an toàn trước khi sửa cấu trúc |
| Viết code theo TDD | `test-driven-development` (hoặc `tdd`), `testing-pytest` (Python), `testing-vitest` (JS/TS) | Red → Green → Refactor |
| Gặp bug / test fail / chạy sai hành vi | `systematic-debugging`, `diagnosing-bugs`, `debug` | Điều tra gốc rễ trước khi vá |
| Kiểm tra lại trước khi báo "xong" | `verification-before-completion` | Chạy lệnh kiểm chứng & đọc output thật |
| Review code / PR / bảo mật | `code-review`, `ponytail-review`, `requesting-code-review`, `receiving-code-review`, `security-scan`, `attack-surface-analysis` | Kiểm tra logic, edge case, lỗ hổng bảo mật |

---

## 3. Frontend, UI/UX & Animation

| Khi nào cần | Skill nên gọi | Ghi chú ngắn |
|---|---|---|
| Tạo UI mới có thẩm mỹ rõ ràng, tránh "AI slop" | `frontend-design`, `frontend-design-direction`, `top-design` | Chọn hướng thẩm mỹ, typography, bố cục |
| Xây dựng hệ thống màu, chữ, spacing, component | `design-system`, `better-colors`, `better-typography`, `better-layout`, `better-ui`, `web-typography` | Token màu, tương phản WCAG, tỷ lệ chữ |
| Audit / sửa UI nhìn còn nghiệp dư hoặc khó dùng | `refactoring-ui`, `better-interface`, `ux-heuristics`, `design-everyday-things`, `steve-jobs-design-review`, `web-design-guidelines` | Chấm điểm & sửa phân cấp thị giác, độ rối |
| Viết React / Next.js chuẩn hiệu năng & a11y | `vercel-react-best-practices`, `vercel-composition-patterns`, `frontend-patterns`, `frontend-a11y`, `high-perf-browser` | Tối ưu render, composition, ARIA/keyboard |
| Làm animation / micro-interaction mượt | `motion-foundations` → `motion-patterns` / `motion-advanced`, `better-motion`, `microinteractions` | Spring presets, gesture, reduced-motion |
| Thiết kế app iOS / SwiftUI | `ios-hig-design`, `liquid-glass-design` | Chuẩn Apple HIG & iOS 26 Liquid Glass |
| Xem thử, chỉnh sửa trực tiếp hoặc test UI trên browser | `ui-canvas`, `webapp-testing`, `ui-demo` | Canvas chỉnh sửa, Playwright test & quay video demo |

---

## 4. Sản phẩm, Chiến lược & Tăng trưởng (`wondelai/skills`)

### 4.1. Chuỗi Guided Journeys (đi từ đầu đến cuối theo từng giai đoạn)
- `create-app`: Từ ý tưởng thô → kiểm chứng → kiến trúc → ra bản đầu tiên.
- `create-website`: Từ trang trắng → thông điệp → thiết kế → tối ưu chuyển đổi.
- `create-business`: Từ ý tưởng → phỏng vấn khách hàng → định vị → định giá → beachhead.
- `improve-app` / `improve-website` / `improve-business`: Đánh giá & nâng cấp sản phẩm/website/mô hình đang chạy nhưng chưa hiệu quả.
- `architecture-optimization`: Tối ưu codebase đang chậm và rối theo từng pha.
- `conversion-optimization`: Tối ưu phễu signup / checkout / landing page bị rò rỉ.
- `grow-app` / `grow-website` / `grow-business`: Xây vòng lặp giữ chân người dùng & động cơ tăng trưởng.

### 4.2. Skill lẻ theo chuyên môn
- **Tìm hiểu người dùng & MVP**: `jobs-to-be-done`, `mom-test`, `continuous-discovery`, `design-sprint`, `lean-startup`, `lean-ux`, `inspired-product`, `37signals-way`.
- **Giữ chân & Tâm lý người dùng**: `hooked-ux`, `improve-retention`, `drive-motivation`, `influence-psychology`.
- **Định vị, Thông điệp & Marketing**: `obviously-awesome`, `good-strategy-bad-strategy`, `blue-ocean-strategy`, `crossing-the-chasm`, `storybrand-messaging`, `made-to-stick`, `hundred-million-offers`, `monetizing-innovation`, `one-page-marketing`, `cro-methodology`, `lean-analytics`, `contagious`, `cold-start-problem`, `scorecard-marketing`, `predictable-revenue`.
- **Quản lý & Vận hành**: `high-output-management`, `team-topologies`, `traction-eos`, `negotiation`.

---

## 5. Tài liệu, Biểu đồ, Video & Nghiên cứu

| Khi nào cần | Skill nên gọi | Ghi chú ngắn |
|---|---|---|
| Vẽ sơ đồ kiến trúc, flowchart, sequence, ER | `diagram-design` | Xuất HTML / SVG / PNG / PDF, hoặc import Mermaid/draw.io |
| Viết README, API docs, runbook | `documentation`, `technical-documentation` | Theo chuẩn Google Developer Docs |
| Xử lý file văn phòng (PDF, Word, Slide, Excel) | `pdf`, `docx`, `pptx`, `xlsx`, `frontend-slides` | Tạo/đọc/trích xuất/chuyển đổi |
| Tạo video giải thích kỹ thuật / React video | `manim-video`, `remotion-video-creation` | Manim animation hoặc Remotion React |
| Nghiên cứu paper / viết báo khoa học | `academic-research-skills-*` (`/ars-full`, `/ars-lit-review`, `/ars-reviewer`), `huggingface-papers` | Đọc paper, kiểm tra trích dẫn, phản biện |
| Huấn luyện / đánh giá / ước tính RAM model Hugging Face | `trl-training`, `huggingface-datasets`, `huggingface-gradio`, `huggingface-local-models`, `hf-mem` | SFT/DPO/GRPO, GGUF local, ước tính VRAM/RAM |

---

## 6. Git, Deploy, Bộ nhớ & Điều phối Agent

| Khi nào cần | Skill nên gọi | Ghi chú ngắn |
|---|---|---|
| Làm việc cô lập trên nhánh mới / dọn commit | `using-git-worktrees`, `crafting-commits`, `finishing-a-development-branch` | Tạo worktree, squash/viết Conventional Commits |
| Chuẩn bị deploy / xử lý sự cố production | `deploy-checklist`, `deploy-to-vercel`, `incident-response`, `release-it`, `dashboard-builder` | Checklist trước ship, postmortem, Grafana/SigNoz |
| Hiểu nhanh codebase lớn / tìm cấu trúc | `graphify` (khi có `graphify-out/`), `smart-explore`, `learn-codebase`, `pathfinder` | Knowledge graph & tree-sitter AST |
| Lưu / tìm ký ức qua các phiên làm việc | `mem-search`, `handoff`, `remember`, `continuous-learning-v2` | Tìm giải pháp cũ hoặc bàn giao sang phiên mới |
| Chạy nhiều việc độc lập song song | `dispatching-parallel-agents`, `run-workflow` | Chia fan-out qua subagent hoặc Python workflow |
| Giữ câu trả lời siêu gọn | `caveman` *(luôn bật)*, `compress` | Giảm token, giữ nguyên độ chính xác kỹ thuật |
