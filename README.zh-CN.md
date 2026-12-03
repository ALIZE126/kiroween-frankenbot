# Frankenbot 真实 VLM 演示

主界面已重做为深色实验室任务控制台，默认接入真实 VLM，并展示实际输入图像、模型响应、分层执行及独立物理结果。

## 本机直接运行

```bash
./run_demo.command
```

本机 `config/services.ini` 已选用 SiliconFlow 的 Qwen/Qwen3-VL-32B-Instruct。密钥只存于该忽略提交的本地文件。打开终端给出的地址，准备好录屏后点击 **Start mission**。支持暂停／继续、重置和 Focus view。默认挑战为 **落箱堵路 → 局部恢复并上报 → VLM 看图选普通箱 → 推箱清障 → 收取绿球**。重置后等待下一次开始，不自动调用模型。

## 配置服务

```bash
cp config/services.example.ini config/services.ini
```

在配置文件中设置 `[services] active` 为 `siliconflow`、`openai`、`bedrock` 或 `custom`，再填写对应服务的模型、地址和凭据。可通过环境变量提供 API Key，也可填在仅本地的 services.ini 中。Amazon Bedrock 使用 AWS SDK 凭据链，可指定 region 和 aws_profile。

```bash
.venv/bin/frankenbot demo --config config/services.ini --service siliconflow
.venv/bin/frankenbot demo --config config/services.ini --service openai
.venv/bin/frankenbot demo --config config/services.ini --service bedrock
```

OpenAI 兼容服务和 Amazon Converse 图像协议已测试；本机已用 SiliconFlow 真实相机输入完成普通分拣，以及落箱后的重新决策：普通箱推开约 1.11 米、易碎箱未动、绿球进入绿桶、红蓝球留在地面。OpenAI／AWS 未使用真实账号调用，不冒称已完成对应现场验证。

## 首次安装

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
cp config/services.example.ini config/services.ini
# 配置所选服务后：
frankenbot demo
```

## 录屏与验证

- 正式演示默认 `llm + vision`，显示真实请求数、延迟和原始响应摘要。
- 相机或服务失败会明确显示，不切成规则演示冒充 VLM。
- 默认挑战使用 ideal-local：模拟相机可见性、已观察对象位姿与记忆；易碎标识由实际 VLM 看图判断。这不是纯图像定位。
- Track 跟随机器人与巷口，抓取／入桶时自动近景；Close 手动近景，Arena 查看全场。
- 观众画面标注已观察对象；实际 VLM 输入单独展示，可切换原图／裁剪，点击放大。
- 界面常驻约束、易碎判断和已接受动作；每个阶段只根据真实事件更新。
- `--speed 2` 会在画面标注 2× 播放；默认速度为 1×。
- `frankenbot verify` 是单独的无网络工程测试入口，不作为正式 VLM 视频路径。

机器人仍是独立编写的简化平面底盘＋笛卡尔夹爪，使用经接近校验的 weld 抓取。原研究目录未修改，旧仓库未授权文件未带入。来源与范围见 THIRD_PARTY_NOTICES.md。

项目大部分代码于 2026-11-10 至 2026-12-03 在 Kiro IDE 中开发（vibe 模式 agent 对话，开启 autopilot）。2026-12-02 抽取为本独立仓库，并在那时新增 .kiro/ 下的 steering 与 spec 文档，它们不是此前开发会话的记录。详见 docs/KIRO_USAGE.md。
