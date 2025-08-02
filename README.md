# 思源智伴Mindmate - Flask版本

基于LangChain的智能多智能体对话系统，支持多智能体协作对话。

## 项目概述

这是一个简化的Flask版本，移除了Redis依赖，使用内存缓存替代，适合快速部署和开发。

### 核心功能

- **多智能体对话**：基于LangChain的多智能体协作对话
- **智能意图识别**：自动识别用户意图并路由到相应智能体
- **教学设计生成**：自动生成完整的教学方案
- **认知冲突创设**：设计引发学生思考的冲突情境
- **教学变式设计**：为同一内容设计多种教学变式
- **思维工具推荐**：推荐适合的思维可视化工具
- **教学反思指导**：指导教师进行教学反思和改进
- **学习效果评估**：设计学习效果评估方案
- **LLM集成**：支持真实的LLM服务（阿里云Qwen-Plus）

## 技术架构

### 后端技术栈
- **Flask**: Web框架
- **LangChain**: AI应用框架
- **文件系统**: 本地文件存储
- **内存缓存**: 简单内存缓存方案
- **阿里云Qwen-Plus**: 大语言模型服务

### 前端技术栈
- **React 18**: 前端框架
- **TypeScript**: 类型安全
- **Ant Design**: UI组件库
- **Socket.IO**: 实时通信

## 系统架构

### 多智能体系统
系统包含8个专门的智能体：

1. **认知冲突Agent**: 专门设计认知冲突情境，引发学生思考
2. **教学变式Agent**: 为同一教学内容设计多种教学变式
3. **思维工具Agent**: 推荐适合的思维可视化工具和策略
4. **教学设计Agent**: 生成完整的教学设计方案
5. **教学反思Agent**: 指导教师进行教学反思和改进
6. **学习评估Agent**: 设计学习效果评估方案
7. **通用教学Agent**: 处理一般性教学问题
8. **问候Agent**: 处理问候和功能询问

### 核心组件

- **意图识别模块**: 自动识别用户查询意图
- **知识检索系统**: 基于文件存储的知识检索
- **多智能体路由**: 根据意图路由到相应智能体
- **响应生成**: 各智能体生成专业响应
- **LLM集成**: 支持真实的LLM服务调用

## LLM配置

系统已集成DeepSeek V3模型：

- **API URL**: https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
- **模型**: deepseek-v3
- **API Key**: 已配置在代码中

### LLM功能特性

- **智能响应**: 根据用户意图生成专业、详细的回答
- **降级机制**: 当LLM不可用时自动降级到模板响应
- **错误处理**: 完善的错误处理和日志记录
- **缓存优化**: 智能缓存减少重复调用

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd multi-agent-dialogue-flask

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 2. 依赖安装

```bash
pip install -r requirements.txt
```

### 3. 环境配置

创建 `.env` 文件：
```env
FLASK_ENV=development
PORT=5000
DATA_PATH=./data
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_API_KEY=your_api_key_here
LOG_LEVEL=INFO
```

### 4. 启动服务

#### 方式一：直接启动
```bash
python app.py
```



#### 方式二：生产环境部署
```bash
# 使用gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### 5. 访问服务

- **API文档**: http://localhost:5000/
- **健康检查**: http://localhost:5000/api/health
- **Agent列表**: http://localhost:5000/api/agents

## API接口

### 聊天接口
```bash
POST /api/chat
Content-Type: application/json

{
  "message": "请帮我设计一个关于数学的教学方案",
  "history": []
}
```

响应示例：
```json
{
  "response": "针对您的查询...",
  "intent": "教学设计生成",
  "confidence": 0.8,
  "agent": "教学设计Agent",
  "knowledge_used": 2,
  "success": true
}
```

### 教学设计生成
```bash
POST /api/design
Content-Type: application/json

{
  "topic": "二次函数",
  "grade": "九年级",
  "subject": "数学"
}
```

### 认知冲突生成
```bash
POST /api/conflict
Content-Type: application/json

{
  "topic": "光合作用"
}
```

### 系统管理接口

#### 健康检查
```bash
GET /api/health
```

#### Agent列表
```bash
GET /api/agents
```

#### 清除缓存
```bash
POST /api/clear-cache
```

## 项目结构

```
mindmate/
├── app.py                 # Flask应用主文件  
├── enhanced_logging.py    # 增强型日志系统
├── version.py             # 版本信息
├── requirements.txt       # Python依赖
├── README.md             # 项目说明
├── SETUP_GUIDE.md        # 设置指南
├── CHANGELOG.md          # 更新日志
├── memory_storage.json   # 数据存储
├── templates/            # 前端模板
└── logs/                 # 日志目录
```

## 测试系统

### 运行应用
```bash
python app.py
```

### 健康检查
```bash
curl http://localhost:5000/api/health
```

### 网络诊断
```bash
python network_diagnostic.py
```

### 测试内容
- 健康检查: `GET /api/health`
- Agent列表获取: `GET /api/agents`
- 聊天API测试: `POST /api/chat`
- 教学设计API测试: `POST /api/design`
- 认知冲突API测试: `POST /api/conflict`
- 缓存清理测试: `POST /api/clear-cache`

## 部署说明

### 开发环境
1. 安装Python 3.11+
2. 配置环境变量
3. 运行 `python app.py`

### 生产环境
1. 使用Docker Compose部署
2. 配置Nginx反向代理
3. 设置SSL证书
4. 配置监控和日志

### 性能优化
1. 使用gunicorn作为WSGI服务器
2. 配置多进程/多线程
3. 使用Redis缓存（可选）
4. 配置负载均衡

## 存储策略

系统使用简单的文件存储和内存缓存：

- **内存缓存**: 快速访问的临时数据
- **文件存储**: 持久化的数据存储
- **存储策略**: 基于文件系统的JSON格式存储
- **缓存清理**: 通过 `/api/clear-cache` 接口手动清理

## 性能优化

1. **异步处理**: 使用Celery处理长时间任务
2. **文件缓存**: 文件系统缓存优化
3. **内存缓存**: 合理使用内存缓存
4. **负载均衡**: 多实例部署
5. **LLM缓存**: 智能缓存LLM响应

## 增强型日志系统

### 🎨 彩色控制台输出
- **DEBUG**: 青色显示，用于调试信息
- **INFO**: 绿色显示，正常操作信息  
- **WARNING**: 黄色显示，警告信息
- **ERROR**: 红色显示，错误信息
- **CRITICAL**: 紫色显示，严重错误

### 📊 专业日志功能
- **🔍 结构化记录**: 支持自定义字段和上下文信息
- **⚡ 性能监控**: 自动记录API调用、LLM响应、缓存操作耗时
- **📄 紧凑格式**: 文件日志采用简洁格式，节省存储空间
- **🔄 自动轮转**: 日志文件自动轮转，防止磁盘占用过大
- **🎯 分级记录**: 不同级别的日志分别记录到不同文件

### 📁 日志文件
- **logs/app.log**: 主要应用日志（紧凑格式）
- **logs/error.log**: 错误日志（JSON格式，便于分析）

## 安全考虑

1. **输入验证**: 所有API输入进行验证
2. **CORS配置**: 跨域请求控制
3. **错误处理**: 避免敏感信息泄露
4. **API限流**: 防止恶意请求
5. **LLM安全**: API密钥安全存储

## 扩展计划

### 短期目标
- [x] 集成真实的LLM服务
- [ ] 完善文件存储模型
- [ ] 添加用户认证
- [ ] 实现文件上传功能

### 长期目标
- [ ] 多语言支持
- [ ] 移动端适配
- [ ] 高级分析功能
- [ ] 社区功能

## 贡献指南

1. Fork项目
2. 创建功能分支
3. 提交代码
4. 创建Pull Request

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交Issue或联系开发团队。 