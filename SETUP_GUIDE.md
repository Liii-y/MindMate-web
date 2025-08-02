# 思源智伴Mindmate配置指南

## 🎯 当前状态

✅ **系统已成功启动**
- 开发模式正常运行
- LangChain警告已修复
- 模拟LLM模式可用

## 🔧 配置API密钥

### 1. 创建 `.env` 文件

在项目根目录创建 `.env` 文件，内容如下：
```
OPENAI_API_KEY=your-api-key-here
```

替换为您的真实API密钥：
```
OPENAI_API_KEY=sk-your-real-api-key-here
```

### 2. 获取API密钥

如果您还没有API密钥，可以：

1. **访问阿里云DashScope**: https://dashscope.console.aliyun.com/
2. **注册账号并登录**
3. **创建API密钥**
4. **将密钥添加到 `.env` 文件**

### 3. 验证配置

配置完成后，启动系统：
```bash
python app.py
```

如果配置正确，您会看到：
```
✅ 检测到API密钥，将使用真实LLM
```

## 📊 系统架构

### 当前模式
- **开发模式**: 使用模拟LLM，适合测试
- **生产模式**: 使用真实LLM，需要API密钥

### 文件结构
```
📁 思源智伴Mindmate
├── 🐍 app.py - 主应用文件
├── 📝 README.md - 项目说明
├── requirements.txt - 依赖配置
├── 🎨 enhanced_logging.py - 增强型日志系统
├── 🏷️ version.py - 版本信息
├── 📋 CHANGELOG.md - 版本更新日志
├── memory_storage.json - 数据存储
├── 📁 logs/ - 日志目录
└── templates/ - 模板目录
```

## 🚀 启动方式

### 开发模式
```bash
python app.py
```

### 生产模式
```bash
export FLASK_ENV=production
python app.py
```



## 📋 功能特性

### ✅ 已实现
- 多智能体对话系统
- LLM专用模式
- 结构化日志系统
- 性能监控
- 环境适配


### 🔧 配置选项
- 开发/生产环境切换
- 模拟/真实LLM切换
- 日志级别控制
- 缓存配置
- 速率限制

## 🎯 下一步

1. **配置API密钥** - 使用真实LLM
2. **测试功能** - 访问 http://localhost:5000
3. **部署生产** - 配置生产环境
4. **监控日志** - 查看 logs/ 目录

## 📞 支持

如果遇到问题，请检查：
1. API密钥是否正确
2. 网络连接是否正常
3. 日志文件中的错误信息
4. 环境变量配置

---

**系统状态**: ✅ 正常运行  
**最后更新**: 2025-08-02 