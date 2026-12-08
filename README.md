# Gemini Pro Cut-Out Shorts

把一个 20–30 秒的短想法或脚本，做成 4K 60fps 竖屏 2D 剪纸卡通 Short（Odd1sOut /《Can we throw trash in a volcano?》风格）。

改编自 Danny Why 的 Claude Code + YouTube Shorts 工作流，改成**一个 Gemini Pro（Google AI Pro）会员 + 开源工具**就能跑通全流程，不用再额外付费买 Higgsfield、ElevenLabs 或付费音效库：

- **画面**：Google Flow（Gemini Pro 自带）+ `gflow` CLI（Nano Banana 2.1），纯色背景生成 + 本地抠图（`scripts/key.py`）
- **配音**：Google Colab（自带算力）跑阿里开源 `Fun-CosyVoice3-0.5B` 自然口语配音 + `faster-whisper` 对齐（`scripts/colab_tts_whisper.py`、`scripts/calibrate_vo.py`）
- **音效**：纯 Python 程序化卡通音效，不用买音效包（`scripts/gen_sfx.py`）
- **动画**：Remotion 4 代码动画（2.5D 多平面镜头、姿势切换、抛物线物理、代码手绘特效）

## 怎么用

这是一个 Agent Skill（Claude Code / Muse 等支持 Skills 的 Agent 可直接使用）。完整步骤见 [SKILL.md](SKILL.md)，核心流程：

1. 写脚本和分镜（20–30 秒，中文约 100–130 字）
2. Colab 合成配音并对齐时间轴
3. `gflow` 生成角色造型，先做一张主角图确认风格再批量生成
4. 本地抠图、生成音效
5. Remotion 渲染输出 2160×3840 4K MP4

## 前置要求

- Gemini Pro（Google AI Pro）账号（Google Flow + Google Colab）
- Node 18+、Remotion 4
- `gflow-cli >= 0.115.0`、`google-colab-cli`
- Python 3（`pillow`、`numpy`、`opencv-python`）+ `ffmpeg`

## 效果参考

用这个 skill 做的第一条成片：《为什么宇航员在太空里不能随便打嗝？》29 秒、2160×3840、60fps。

## License

MIT
