# Padoru Padoru Remake

基于 Bilibili 原视频 `BV18J411t7tA`（`Padoru Padoru !原版.mp4`，1280×720，30 fps，340 帧）制作的多角色 Padoru 替换与三段合集备份仓库。

![全明星三段总览](previews/verify_trilogy.png)

## 最终成片

> 每段均包含 **720P 原尺寸** 与 **360P 怀旧低分辨率** 两个版本；每段内部往返之间以及 3 段之间均为精确 **2.00s（60 帧）** 空走廊与纯静音停顿，尾音使用 **0.28s 纯余弦淡出**（无混响），并实现**走廊双向平滑运镜**（从左往右时走廊向左滚动，从右往左时走廊向右逆向滚动）。

| 视频 | 时长 | 帧数 | 说明 |
| --- | ---: | ---: | --- |
| `Padoru Padoru_全明星三段合集.mp4` (+ `_低分辨率360p.mp4`) | 72.50s | 2175 | 1紫蓝 → 2肌肉 → 3橙色（6 趟完整往返） |
| `Padoru Padoru_紫蓝双人版.mp4` (+ `_低分辨率360p.mp4`) | 23.97s | 719 | 紫猫娘 L→R（白袋）+ 鲸鱼娘 R→L（白袋） |
| `Padoru Padoru_真人换头反转版.mp4` (+ `_低分辨率360p.mp4`) | 22.77s | 683 | 硬汉脸 L→R（白袋）+ R→L（白袋里横置笑脸真人头，背面保持正面盯镜头） |
| `Padoru Padoru_橙女xQc反转版.mp4` (+ `_低分辨率360p.mp4`) | 22.77s | 683 | 橙色女孩 L→R（白袋）+ R→L（白袋里放大版 xQc `128×105px`） |

仓库同时保留了早期单角色版本（鲸鱼娘版、紫猫娘版、真人换头版、原版对比）以及原视频 `Padoru Padoru !原版.mp4`。

## 目录结构

- `whale_padoru_sprites/`：鲸鱼娘四向透明立绘与整合图
- `purple_cat_padoru_sprites/`：紫猫娘（异色瞳）四向透明立绘与整合图
- `orange_xqc_sprites/`：橙色女孩四向透明立绘与正面 xQc 抠图头部（`xqc_head.png`）
- `real_padoru_stickers/`：真人换头版硬汉脸、圣诞帽、横置笑脸头部贴纸
- `assets/`：去角色拼接后的走廊全景背景 `hallway_pano_clean.png` 与逐帧追踪数据 `track_meta.json`
- `previews/`：合集六段总览、四向姿势验证与角色三视图预览
- `scripts/`：视频下载、背景重建、角色抠图、逐帧追踪、双向运镜合成与校验脚本（主合成脚本：`scripts/build_all_trilogy.py`）

## 技术细节

- **动作复刻**：按原视频逐帧提取角色位置、节奏加速、转身停顿帧（`f252`）、姿态上下浮动与 5 次抛物线跳跃。
- **双向运镜**：在 `hallway_pano_clean.png` 无拉伸区间 `[-11.50, +44.26]` 内平滑往返滚动（行程 `55.76 px`，速度 `0.280 px/帧`），仅翻转角色图层，不翻转走廊背景。
- **运行环境**：Python + `numpy` + `ffmpeg` / `ffprobe`（脚本中本地路径指向制作时的目录，复用时需按需调整路径并先将原视频解码为 `frames_rgb24.raw`）。

## 致谢

- 原视频来源：Bilibili `BV18J411t7tA`（Fate/Extra Nero Padoru），仅作个人鬼畜二创与备份存档使用。
