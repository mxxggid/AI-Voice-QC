# AI 客服语音质检
**AI Voice QC** · 录音转写 · 可配置评分 · 时间片证据 · Excel 复核

> 一通电话被扣了 60 分。复核人员能否追溯到哪三条规则、哪一句话、哪几秒录音？

[样例实跑](#样例实跑) · [业务全景](#业务全景) · [评分机制](#评分机制) · [接入录音](#接入录音) · [故障定位](#故障定位)

## 样例实跑

从已有转写开始，无需下载语音模型。使用 Python 3.12，在仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python quality_check.py --transcripts examples --output quality_report.xlsx
```

打开工作簿。先在「汇总」筛出未通过的通话，再用通话 ID 到「明细」核对规则、原因、关键词和证据。

| 虚构通话 | 转写内容 | 预期结果 |
| --- | --- | --- |
| [A](examples/A.json) | 您好，我来确认进度。感谢您的来电。 | **100 / 100**，无投诉，无需触发安抚要求 |
| [B](examples/B.json) | 您好，我要投诉。不归我管。感谢来电。 | **40 / 100**，缺少确认、缺少安抚、出现推诿 |

试着只把 B 的「不归我管」替换成「抱歉，我来确认」，同步修改 `text` 和 `segments`，重新生成报告。三处扣分应一起消失。这是验证规则修改是否符合业务预期的最小实验。

## 业务全景

```mermaid
flowchart TD
  subgraph upstream[原业务系统 · 上游]
    A[凭证预检] --> B[同步换货服务单]
    B --> C[采集服务单详情]
    C --> D[匹配与下载录音]
  end
  subgraph core[本仓库 · 可独立运行]
    E[音频] --> F[语音识别]
    F --> G[JSON 时间片与 TXT 正文]
    G --> H[规则评分]
    I[规则 JSON] --> H
    H --> J[Excel 汇总与明细]
  end
  D -.授权文件.-> E
  G -.原系统.-> K[飞书回填转写]
  K --> L[生成并回传报告附件]
  L --> M[发送合格提醒]
```

原版桌面程序的 `aftersales_unified_gui.py → run_pipeline_once` 按图中业务顺序串行执行，任何一步失败都会提前结束。下载完成后等待 2 秒再转写，给飞书记录同步留出时间。另一路 `aftersales_qc_watcher.py` 通过 `scan_once → is_pending → process_record` 处理待办记录并更新看板。两条路径排查入口不同。

公开版以授权录音或脱敏文本为起点，保留转写和规则评估。企业采集器、工作台、飞书回写、HTML/PDF 报告与提醒依赖原业务环境，未随仓库发布。Excel 是此版本的最终输出。

## 评分机制

[quality_check.py](quality_check.py) 把规则和转写分开处理。语音模型负责听写，分值由 [qc_rules.json](qc_rules.json) 决定，修改规则后可直接复用转写文件。

| 函数 | 处理 | 容易忽略的细节 |
| --- | --- | --- |
| `iter_transcript_files` | 递归枚举 TXT 与 JSON | 同路径同名优先 JSON，避免重复计分 |
| `load_transcript` | 读取 call_id、text、segments | ID 缺失时使用文件名，正文去除空白 |
| `scoped_text` | 按 start、end、all 截取检查区间 | window_chars 以字符计，和秒数无关 |
| `evaluate_rule` | 判断必说、禁说和条件必说 | 投诉触发词从全文检索，安抚词按规则范围检索 |
| `segment_evidence` | 用命中词查找转写片段 | 无时间片时只能依靠文字复核 |
| `evaluate_transcript` | 累加得分，收集未通过规则 | 全部通过才标记合格 |

每条规则默认 20 分。`required_any` 至少命中一个关键词，`forbidden_any` 必须全部避开，`conditional_required_any` 仅在场景触发后要求命中。增加第六条规则会让满分变为 120，若要保持百分制需同时调整计分方案。

**复核边界**：评分扫描整段文本。客户复述客服禁语、识别错字、否定句和角色混淆都可能误判。即使开启双声道标注，评分也不会自动排除客户发言。请回听原音再作判断。

## 接入录音

先准备 FFmpeg、FFprobe，确认两个命令都在 PATH。基础依赖仅覆盖报表与脚本入口。按所选引擎另外安装模型依赖，首次运行可能需要联网下载权重。

```bash
# 方案一：SenseVoice，默认使用 iic/SenseVoiceSmall
python -m pip install torch torchaudio funasr modelscope
python mp3_transcribe.py --input data --engine sensevoice --output-dir transcripts

# 方案二：Whisper
python -m pip install openai-whisper
python mp3_transcribe.py --input data --engine whisper --whisper-model base

# 共用评分入口
python quality_check.py --transcripts transcripts --rules qc_rules.json --output quality_report.xlsx
```

[mp3_transcribe.py](mp3_transcribe.py) 支持文件或目录。若源文件确实按左右声道分配角色，可在 SenseVoice 命令追加 `--stereo-roles --left-role 顾客 --right-role 客服`。程序按声道提取音频、检测发言区间并合并时间线。单声道混音无法靠这个选项恢复说话人。另有可选阿里云接口，会向外部服务发送音频，使用前需确认授权及服务配置。

## 故障定位

| 现象 | 优先检查 |
| --- | --- |
| 没有生成报告 | 输入目录是否有 UTF-8 的 TXT 或 JSON，输出工作簿是否被 Excel 锁定 |
| 改了 TXT 分数不变 | 同名 JSON 是否仍在目录里，真正参与评分的是其 text 字段 |
| 分数正确但证据错位 | 检查 segments 的 start、end、text 与正文是否对应 |
| 录音条数多于结果 | 不同目录同名音频会写入同一个输出文件，预先分配唯一文件名 |
| 本地转写失败 | 先查 FFmpeg 路径，再核对模型缓存与 PyTorch、音频库版本 |

仓库只包含合成样例。离线评分和报表已验证，真实音频模型与云端接口需要在目标环境联调。请把原音、转写和报表放在受控目录，避免将包含个人信息的文件提交到 Git。

### 回归测试

在仓库根目录执行 `python -m unittest -v`，使用随仓库提供的样例校验默认规则。修改样例或默认规则时请同步更新测试预期。
