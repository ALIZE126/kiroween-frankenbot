# Frankenbot 独立参赛项目

保留用户新增的分层 Agent、实验室场景与决策面板，并独立编写了模型和控制适配器。原研究目录未修改。

## 启动

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
frankenbot demo
```

本机已经配置了 `.venv`，直接运行 `./run_demo.command` 即可。浏览器打开终端给出的本地地址。默认演示无需 API Key，显示真实 MuJoCo 渲染、各层决策状态及任务验证。Mac 无需 Tk 或 mjpython。

```bash
.venv/bin/frankenbot verify
.venv/bin/python -m pytest
```

`verify` 根据实际球体和料箱位置判断成功，失败／超时返回非零退出码。源码和 wheel 都可单独分发，不依赖原研究目录。

## 范围

- 保留：新增实验室及 CC0 资源、TaskAgent、SkillAgent、感知与记忆接口、任务／技能验证、实验场景和实时面板。
- 新编写：独立打包和入口、平面移动底盘、笛卡尔夹爪、A* 适配器、跟踪接口、场景组装和浏览器实时渲染。
- 排除：原第三方仓库已有文件、原机器人 XML、原控制器、原 A*／跟踪器／查看器／FSM、密钥配置、历史日志和录像。

机器人是简化仿真模型：底盘 X/Y/yaw 速度执行器、笛卡尔机械臂、通过接近检查后使用 weld 抓取。它不表示原轮式底盘动力学或真实接触抓取能力。默认规则后端不理解任意自然语言；LLM/VLM 需显式配置，尚未接入真实供应商验证。

## 参赛准备

按 Frankenstein 组织叙事。提交字段草稿在 `docs/SUBMISSION.md`。`.kiro/` 已备好 specs 和 steering，但它们由 Codex 生成，真实 Kiro 开发及证明仍需完成；不伪造使用记录或开发日期。

来源记录在 `THIRD_PARTY_NOTICES.md` 和 `docs/source-manifest.json`。开源许可证为 MIT，Poly Haven 素材保持 CC0。
