# VLM 服务与录屏界面

用户已确定：主演示使用真实 VLM，可选 OpenAI、Amazon Bedrock、SiliconFlow 或自定义兼容服务；界面采用深色实验室风格。

实现范围：
- config/services.example.ini 提供命名服务配置；本地 config/services.ini 保留当前 SiliconFlow 服务，密钥不进入 Git 或分发包。
- 服务分别使用 OpenAI Chat Completions 或 Bedrock Converse；只传实际相机图像，错误明确展示，不降级为规则演示。
- demo 默认 fragile_recovery + ideal-local + llm + vision：两箱真实落地堵路，上报后由 VLM 根据易碎标识选箱；启动后等待点击开始；verify 默认保留无网络的工程验证路径。
- 新界面：大幅实时仿真、实际 VLM 输入帧、模型响应／校验、分层执行、任务进度和事件记录；提供开始、暂停／继续及重置。
- 单线程拥有物理／相机／控制；HTTP 只收命令和读快照。服务切换通过配置文件或 --service，运行中不切换供应商。

验收：配置隔离测试、两种传输协议测试、控制与状态测试、完整回归测试、SiliconFlow 真图请求与完整任务、夸克视觉检查、独立安装包验证。AWS/OpenAI 未配置真实凭据时不冒称现场验收成功。

观众视角使用独立近景追踪相机：接近／落箱／推箱看巷口，抓取／放球自动切近景，可手动选 Track、Close、Arena。物体标签仅用于观众展示，不加入 VLM 图像。实际模型输入支持原图／裁剪切换和点击放大；约束、视觉判断与已接受动作常驻显示。阶段进度来自环境事件、真实请求、实际下发及独立结果，不按视频时间假设。
