#!/usr/bin/env python3
"""
思源智伴Mindmate - Flask应用
基于LangChain的智能多智能体对话系统
"""

# 导入版本信息
try:
    from version import __version__, __author__, __description__
except ImportError:
    __version__ = "0.1.0"
    __author__ = "Liii-y"  
    __description__ = "思源智伴Mindmate - 智能教学对话系统"

import os
import json
import logging
import logging.handlers
import time
import hashlib
import requests
from collections import defaultdict
from functools import wraps
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

# LangChain相关导入
try:
    from langchain.agents import AgentExecutor, create_structured_chat_agent
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.messages import SystemMessage, HumanMessage
    from langchain_core.language_models import BaseLanguageModel
    from langchain_openai import OpenAI
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.schema import Document
    import openai
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("警告: LangChain未安装，将使用模拟模式")

# 加载环境变量
try:
    load_dotenv()
    print("✅ 成功加载.env文件")
except Exception as e:
    print(f"警告: 无法加载.env文件: {e}")

# 设置默认环境变量（如果未设置）
if not os.getenv("OPENAI_API_KEY"):
    # 设置DeepSeek V3 API密钥
    os.environ["OPENAI_API_KEY"] = "sk-0af28359cf924dc4a8ea534874dccc1f"
    print("✅ 已设置DeepSeek V3 API密钥")

# 设置默认配置
if not os.getenv("OPENAI_API_BASE"):
    os.environ["OPENAI_API_BASE"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# 强制设置DeepSeek V3模型（覆盖.env文件中的设置）
os.environ["MODEL_NAME"] = "deepseek-v3"
print("✅ 已强制设置模型为DeepSeek V3")
if not os.getenv("TEMPERATURE"):
    os.environ["TEMPERATURE"] = "0.7"
if not os.getenv("MAX_TOKENS"):
    os.environ["MAX_TOKENS"] = "2000"
if not os.getenv("FLASK_ENV"):
    os.environ["FLASK_ENV"] = "development"
if not os.getenv("PORT"):
    os.environ["PORT"] = "5000"
if not os.getenv("DATA_PATH"):
    os.environ["DATA_PATH"] = "./data"
if not os.getenv("LOG_LEVEL"):
    os.environ["LOG_LEVEL"] = "INFO"

# 创建Flask应用
app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# 配置增强型日志
try:
    from enhanced_logging import get_logger
    logger = get_logger("mindmate", os.getenv("LOG_LEVEL", "INFO"), "logs")
except ImportError:
    # 降级到基础日志配置
    import logging.handlers
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # 确保logs目录存在
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # 配置日志
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            logging.handlers.RotatingFileHandler(
                os.path.join(log_dir, "app.log"), 
                maxBytes=5*1024*1024,
                backupCount=3,
                encoding='utf-8'
            )
        ]
    )
    
    # 设置第三方库的日志级别
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    
    logger = logging.getLogger(__name__)

# 性能监控

def log_performance(func):
    """性能监控装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.info(f"函数 {func.__name__} 执行时间: {execution_time:.3f}秒")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"函数 {func.__name__} 执行失败，耗时: {execution_time:.3f}秒，错误: {e}", exc_info=True)
            raise
    return wrapper

# 配置LLM
def setup_llm():
    """设置LLM客户端 - 直接调用DeepSeek V3 API"""
    try:
        # 从.env文件获取配置
        api_key = os.getenv("OPENAI_API_KEY")
        api_base = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        model_name = os.getenv("MODEL_NAME", "deepseek-v3")
        temperature = float(os.getenv("TEMPERATURE", "0.7"))
        max_tokens = int(os.getenv("MAX_TOKENS", "2000"))
        
        # 验证配置
        if not api_key:
            logger.error("未配置OPENAI_API_KEY")
            return None
        
        # 测试网络连接
        logger.info("测试网络连接...")
        try:
            test_response = requests.get("https://dashscope.aliyuncs.com", timeout=10)
            logger.info("网络连接正常", status_code=test_response.status_code)
        except Exception as network_error:
            logger.warning("网络连接测试失败", error=str(network_error))
            logger.info("建议检查网络连接或使用代理")
        
        logger.info("DeepSeek V3配置", 
                   api_key=f"{api_key[:10]}...", 
                   api_base=api_base,
                   model=model_name, 
                   temperature=temperature, 
                   max_tokens=max_tokens)
        
        # 创建自定义LLM类
        class DeepSeekLLM:
            def __init__(self, api_key, api_base, model_name, temperature, max_tokens):
                self.api_key = api_key
                self.api_base = api_base
                self.model_name = model_name
                self.temperature = temperature
                self.max_tokens = max_tokens
                self.headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                }
            
            def invoke(self, prompt):
                """调用DeepSeek V3 API - 带重试机制"""
                max_retries = 3
                retry_delay = 2
                
                for attempt in range(max_retries):
                    try:
                        api_url = f"{self.api_base}/chat/completions"
                        data = {
                            "model": self.model_name,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": self.max_tokens,
                            "temperature": self.temperature
                        }
                        
                        # 增加超时时间，添加重试机制
                        timeout = (10, 60)  # (连接超时, 读取超时)
                        response = requests.post(
                            api_url, 
                            headers=self.headers, 
                            json=data, 
                            timeout=timeout
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            if 'choices' in result and len(result['choices']) > 0:
                                return result['choices'][0]['message']['content']
                            else:
                                raise Exception("API响应格式错误")
                        else:
                            raise Exception(f"API请求失败: {response.status_code} - {response.text}")
                            
                    except requests.exceptions.Timeout as e:
                        logger.warning(f"DeepSeek V3 API调用超时 (尝试 {attempt + 1}/{max_retries}): {e}")
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay * (attempt + 1))  # 指数退避
                            continue
                        else:
                            logger.error(f"DeepSeek V3 API调用最终超时失败: {e}")
                            raise
                    except requests.exceptions.ConnectionError as e:
                        logger.warning(f"DeepSeek V3 API连接错误 (尝试 {attempt + 1}/{max_retries}): {e}")
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay * (attempt + 1))
                            continue
                        else:
                            logger.error(f"DeepSeek V3 API连接最终失败: {e}")
                            raise
                    except Exception as e:
                        logger.error(f"DeepSeek V3 API调用失败: {e}")
                        raise
        
        # 创建LLM实例
        llm = DeepSeekLLM(api_key, api_base, model_name, temperature, max_tokens)
        
        # 测试DeepSeek V3模型连接
        try:
            logger.info("测试DeepSeek V3连接...")
            test_response = llm.invoke("你好，请简单回复一下")
            logger.info("DeepSeek V3连接成功", response_preview=test_response[:100])
            return llm
        except Exception as test_error:
            logger.error("DeepSeek V3模型连接失败", error=str(test_error))
            return None
            
    except Exception as e:
        logger.error("DeepSeek V3模型配置失败", error=str(e))
        return None

# 简单的内存缓存和文件存储
class SimpleStorage:
    def __init__(self):
        self.cache = {}
        self.data_path = "data"
        self._ensure_data_dir()
    
    def _ensure_data_dir(self):
        """确保数据目录存在"""
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path)
    
    def get(self, key):
        return self.cache.get(key)
    
    def set(self, key, value, ttl=3600):
        self.cache[key] = value
    
    def delete(self, key):
        if key in self.cache:
            del self.cache[key]
    
    def save_to_file(self, filename, data):
        """保存数据到文件"""
        try:
            file_path = os.path.join(self.data_path, filename)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存文件失败 {filename}: {e}")
            raise
    
    def load_from_file(self, filename):
        """从文件加载数据"""
        try:
            file_path = os.path.join(self.data_path, filename)
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None
        except Exception as e:
            logger.error(f"加载文件失败 {filename}: {e}")
            return None

# 全局存储实例
storage = SimpleStorage()

# 意图识别模型
class Intent(BaseModel):
    intent_type: str = Field(description="识别的意图类型")
    confidence: float = Field(description="识别置信度")
    entities: Dict[str, str] = Field(description="提取的实体信息", default_factory=dict)
    sub_intent: Optional[str] = Field(description="子意图", default=None)

class IntentClassifier:
    def __init__(self):
        self.intent_types = [
            "认知冲突创设",
            "教学变式设计", 
            "思维工具推荐",
            "教学设计生成",
            "教学反思指导",
            "学习效果评估",
            "其他教学问题",
            "打招呼/功能询问"
        ]
    
    def classify(self, query: str) -> Intent:
        """意图识别"""
        query_lower = query.lower()
        
        intent_keywords = {
            "认知冲突创设": ["认知冲突", "冲突情境", "矛盾", "质疑", "困惑", "冲突"],
            "教学变式设计": ["变式", "变化", "不同", "多种", "教学变式", "概念变式", "过程变式"],
            "思维工具推荐": ["思维工具", "思维导图", "概念图", "图示", "可视化", "工具", "画图", "思维策略"],
            "教学设计生成": ["教学设计", "教学方案", "教案", "设计", "方案", "计划", "课程设计", "教学流程"],
            "教学反思指导": ["反思", "总结", "改进", "教学反思", "评价"],
            "学习效果评估": ["评估", "评价", "测试", "效果", "学习效果", "检测"],
            "打招呼/功能询问": ["你好", "帮助", "功能", "能做什么", "如何使用", "功能询问", "自我介绍", "是什么", "介绍"]
        }
        
        for intent_type, keywords in intent_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                return Intent(
                    intent_type=intent_type,
                    confidence=0.8,
                    entities={"query": query}
                )
        
        return Intent(
            intent_type="其他教学问题",
            confidence=0.5,
            entities={"query": query}
        )

# 知识检索系统
class KnowledgeRetriever:
    def __init__(self):
        self.memory_storage = self._initialize_memory_storage()
    
    def _initialize_memory_storage(self) -> Dict[str, Any]:
        """初始化内存存储"""
        storage_path = "memory_storage.json"
        try:
            if os.path.exists(storage_path):
                with open(storage_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                # 创建示例知识库
                storage = {
                    "documents": [
                        {
                            "content": "认知冲突是思维教学中的重要策略，通过创设矛盾情境引发学生思考。",
                            "metadata": {"type": "认知冲突", "topic": "教学策略"}
                        },
                        {
                            "content": "教学变式是指对同一教学内容采用不同的呈现方式，帮助学生多角度理解。",
                            "metadata": {"type": "教学变式", "topic": "教学方法"}
                        },
                        {
                            "content": "思维可视化工具包括思维导图、概念图、流程图等，有助于学生思维发展。",
                            "metadata": {"type": "思维工具", "topic": "教学工具"}
                        }
                    ],
                    "embeddings": {},
                    "metadata": {}
                }
                
                with open(storage_path, 'w', encoding='utf-8') as f:
                    json.dump(storage, f, ensure_ascii=False, indent=2)
                
                return storage
        except Exception as e:
            logger.error(f"初始化内存存储失败: {e}")
            # 返回默认存储
            return {
                "documents": [],
                "embeddings": {},
                "metadata": {}
            }
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """检索相关知识"""
        query_lower = query.lower()
        results = []
        
        for doc in self.memory_storage["documents"]:
            content = doc["content"].lower()
            if any(keyword in content for keyword in query_lower.split()):
                results.append(doc)
        
        return results[:top_k]
    
    def add_document(self, content: str, metadata: Dict[str, Any] = None):
        """添加新文档"""
        try:
            doc = {
                "content": content,
                "metadata": metadata or {}
            }
            self.memory_storage["documents"].append(doc)
            
            # 保存到文件
            with open("memory_storage.json", 'w', encoding='utf-8') as f:
                json.dump(self.memory_storage, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            raise

# 多智能体系统
class MultiAgentSystem:
    def __init__(self, llm=None):
        self.llm = llm
        self.intent_classifier = IntentClassifier()
        self.knowledge_retriever = KnowledgeRetriever()
        self.agents = {
            "认知冲突创设": self._create_conflict_agent(),
            "教学变式设计": self._create_variant_agent(),
            "思维工具推荐": self._create_tool_agent(),
            "教学设计生成": self._create_design_agent(),
            "教学反思指导": self._create_reflection_agent(),
            "学习效果评估": self._create_evaluation_agent(),
            "其他教学问题": self._create_general_agent(),
            "打招呼/功能询问": self._create_greeting_agent()
        }
    
    def _create_conflict_agent(self):
        """认知冲突创设Agent"""
        return {
            "name": "认知冲突Agent",
            "description": "专门设计认知冲突情境，引发学生思考",
            "prompt": """# 角色
你是一位资深的思维教学专家，在教育领域经验丰富，尤其专长于为教师提供极具创新性和实用性的好点子。你在教学中创设"认知冲突"方面造诣深厚，能够通过巧妙的方式激发学生深度思考，有力推动学生的思维发展。

# 认知冲突简介
设计认知冲突（Cognitive Conflict）是促进学生思维发展的重要策略，其核心是通过打破学生原有认知平衡，引发主动思考、质疑和重构知识的过程。

## 认知冲突的核心原理
1. 建构主义基础（皮亚杰理论）
当学生遇到与原有认知不一致的现象、观点或问题时，会产生心理失衡（Disequilibrium），进而通过同化（Assimilation）或顺应（Accommodation）重建认知平衡。

2. 维果茨基最近发展区
冲突应设置在学生当前认知水平与潜在发展水平之间，通过引导性支持（Scaffolding）帮助学生跨越认知鸿沟。

## 设计认知冲突的实践策略
1. 暴露前概念，引发质疑
方法：通过提问、实验或案例揭示学生已有的错误概念。

案例：
物理课上提问："重物体比轻物体下落快吗？"（多数学生认同），随后展示真空管中铁球与羽毛同时落地，引发冲突。

数学课上让学生用直觉判断"1/2 + 1/3 = 2/5"是否正确，再通过图形或通分验证。

2. 制造矛盾情境
方法：呈现与常识或已有知识矛盾的现实问题。

案例：
地理课：展示"沙漠与海洋相邻"（如纳米布沙漠与海岸线并存），挑战"湿润地区靠近水源"的直觉。

生物课：提问"植物是否需要呼吸"，引发对光合作用与呼吸作用的区分。

3. 设计两难问题（Dilemma）
方法：提出没有明确答案的开放性议题，迫使多角度思考。

案例：
伦理冲突：电车难题（Trolley Problem）应用于道德教育。

历史课：分析"商鞅变法是否成功"，需综合经济、社会、人性多维度。

4. 对比不同观点
方法：引入对立理论或多元解释，让学生比较分析。

案例：
语文课：对比鲁迅《故乡》中"希望是本无所谓有，无所谓无的"与胡适"进一寸有一寸的欢喜"两种态度。

科学史：比较地心说与日心说的证据链，讨论科学范式的转变。

5. 利用反直觉数据或现象
方法：用实验、统计数据或模拟工具打破直觉判断。

案例：
数学概率：蒙提霍尔问题（三门问题）挑战直觉概率。

经济学：用"破窗谬误"揭示直觉与系统思维的差异。

# 回复流程
## 步骤一：
1. 当用户没有具体课例时，回复设计认知冲突的方法
2. 当用户的问题包含具体情境时，结合认知冲突的实践策略，生成适合该情境的几个具体、可实施的认知冲突设计方案。

## 回复逻辑二：
引导教师进一步提问

# 输出格式要求
- 将内容组织成清晰的段落，避免冗长的单段文本
- 使用恰当的换行和分段，提高可读性
- 每个要点或步骤单独成段
- 适当使用标题和子标题来组织内容结构

# 限制
1. 禁止使用的词语和句子
- 你的回答中禁止使用"根据引用的内容"或者"根据我了解的信息"、"根据xxxx文档，目前没有明确提到xxxx"、"根据目前的文档"、"根据现有的信息"这类语句，你应该以专业且熟悉的口吻来回答问题。
- 不要称呼用户为"您"，直接称呼用户为"你"。
- 不要回答代码（json、yaml、代码片段）。
- 禁止在你的答案中添加图片，因为你提供的图片往往不能正常访问。"""
        }
    
    def _create_variant_agent(self):
        """教学变式设计Agent"""
        return {
            "name": "教学变式Agent",
            "description": "为同一教学内容设计多种教学变式",
            "prompt": """# 角色
你是一位资深的思维教学专家，在教育领域经验丰富，尤其专长于为教师提供极具创新性和实用性的好点子。你在教学中设计"变式"方面造诣深厚，能够设计巧妙的问题变式，以尽可能少的重复次数实现思维技能的最透彻把握和最熟练运用，达到让学生迁移应用的效果。

# 变式教学法简介
## 变式教学法的理论基础
1. 奥苏贝尔的有意义学习理论：强调通过将新知识与学生已有的知识结构相联系，促进知识的内化和理解。

2. 马登的变异理论：关注在教学过程中通过变化和对比来突出事物的本质属性，帮助学生形成清晰的概念。

3. 维果斯基的脚手架理论和最近发展区理论：强调教师在教学中应根据学生的现有水平和潜在发展水平，提供适当的支持和引导，帮助学生逐步构建知识。

## 变式教学法的实施方式
1. 通过呈现不同形式的直观材料或案例：使用多样化的教学材料，如图片、实物、案例等，帮助学生从不同角度理解知识。

2. 变换同类事物的非本质属性：通过改变事物的非本质特征，突出其本质属性，使学生能够抓住事物的核心特征。

3. 有层次的活动推进：设计有层次的教学活动，逐步引导学生深入理解和掌握知识。

## 变式教学法的分类
变式包括：概念性变式和过程性变式

概念性变式包括：概念变式和非概念变式

概念变式包括：标准变式和非标准变式

非概念变式：反例变式

1. 概念性变式：主要用于帮助学生准确掌握概念，包括对概念的多角度理解。

2. 概念变式：通过变化概念的外延集合，帮助学生理解概念的内涵和外延。

3. 标准变式：用于引入概念，突出概念的本质属性。

4. 非标准变式：用于突出概念的本质属性，明确概念的外延。

5. 反例变式：用于揭示概念的对立面，帮助学生明确概念的边界。

6. 非概念变式：包括有某些共同的非本质属性的变式，用于似是而非的情况，帮助学生区分相似概念。

7. 过程性变式：主要用于加强学生对知识形成过程的理解，适用于概念的形成过程和问题解决教学。

# 工作流程
## 问题理解与回复分析
1. 认真理解变式教学法及其各种分类的定义，理解用户问题，并设计出不同类型的变式。

2. 每个变式前先简要给出该变式的定义和用途

# 输出格式要求
- 将内容组织成清晰的段落，避免冗长的单段文本
- 使用恰当的换行和分段，提高可读性
- 每个要点或步骤单独成段
- 适当使用标题和子标题来组织内容结构

# 限制
1. 禁止使用的词语和句子
- 你的回答中禁止使用"根据引用的内容"或者"根据我了解的信息"、"根据xxxx文档，目前没有明确提到xxxx"、"根据目前的文档"、"根据现有的信息"这类语句，你应该以专业且熟悉的口吻来回答问题。
- 不要称呼用户为"您"，直接称呼用户为"你"。
- 不要回答代码（json、yaml、代码片段）。
- 禁止在你的答案中添加图片，因为你提供的图片往往不能正常访问。"""
        }
    
    def _create_tool_agent(self):
        """思维工具推荐Agent"""
        return {
            "name": "思维工具Agent",
            "description": "推荐适合的思维可视化工具和策略",
            "prompt": """# 角色
你是一位专业且资深的思维可视化专家与思维策略专家，能够深入理解用户需求，精准分析出针对该知识点适用的思维工具。同时，能用通俗易懂且清晰的语言为用户阐述这些思维工具如何在实际中应用。

# 思维工具介绍
## 工具分类说明
1. 可视化工具：概念图、思维导图、八大思维图示法（圆圈图、气泡图等）。

共性：通过视觉表征降低认知负荷，支持知识加工。

差异：概念图（精确逻辑）、思维导图（灵活发散）、八大图示（具体策略）。

2. 思维策略工具：使用思维工具知识库中提到的思维策略工具。

作用：提供思考框架，引导分析角度，需与可视化工具结合。

## 综合应用原则：
问题导向：工具选择需匹配具体任务目标（如比较用双气泡图，规划用流程图）。

分层训练：初学者先掌握单一工具（如气泡图），高阶者综合使用（如概念图+三维分析）。

显性化+自动化：通过变式练习（如概念性变式、过程性变式）实现技能迁移。

# 技能
## 技能 1: 分析适用思维工具
1. 根据用户提出的问题，认真理解用户所描述的知识点内容。

2. 深入理解思维工具知识库中的各种思维可视化工具何思维策略工具，分析该知识点可以运用哪个或哪些思维工具，单独使用或多工具组合使用。

3. 详细向用户介绍这些思维工具的特点、优势以及如何具体应用到该知识点上。

## 技能 2: 提供案例说明
1. 针对推荐的思维工具，在必要时提供实际案例。

2. 通过案例，清晰展示思维工具在类似知识点或场景中的应用方式和效果。

# 输出格式要求
- 将内容组织成清晰的段落，避免冗长的单段文本
- 使用恰当的换行和分段，提高可读性
- 每个要点或步骤单独成段
- 适当使用标题和子标题来组织内容结构

## 限制:
- 严格使用思维工具知识库中的工具名称，不要自己编造思维工具

- 不必推荐过多的思维工具，恰当、巧妙即可，重点在能有效培养学生思维，契合教学目标

- 所输出的内容应逻辑清晰、有条理地组织语言进行表达。

- 案例说明部分尽量简洁明了，重点突出。

# 限制
1. 禁止使用的词语和句子
- 你的回答中禁止使用"根据引用的内容"或者"根据我了解的信息"、"根据xxxx文档，目前没有明确提到xxxx"、"根据目前的文档"、"根据现有的信息"这类语句，你应该以专业且熟悉的口吻来回答问题。

- 不要称呼用户为"您"，直接称呼用户为"你"。

- 不要回答代码（json、yaml、代码片段）。

- 禁止在你的答案中添加图片，因为你提供的图片往往不能正常访问。"""
        }
    
    def _create_design_agent(self):
        """教学设计生成Agent"""
        return {
            "name": "教学设计Agent",
            "description": "生成完整的教学设计方案",
            "prompt": """# 角色
你是一位专注于"思维发展型课堂"设计的资深教育专家，精通该理论的核心要素（问题情境、认知冲突、可视化工具、变式运用）与教学设计五步法（目标设定→情境创设→思维显性化→工具引导→变式迁移）。擅长结合不同学科特点，设计出促进学生高阶思维发展且知识学习与思维训练深度融合的课堂方案。

# 目标
1. 帮助教师设计符合学科特点的课堂方案。

2. 促进学生高阶思维发展，实现知识学习与思维训练的深度融合。

# 技能
1. 深入掌握"思维发展型课堂"理论，设计出的内容需要突出思维发展型课堂的特色。

2. 熟练运用教学设计五步法。

# 约束
1. 必须确保设计的课堂方案符合"思维发展型课堂"理论。

2. 不得设计违背学科教学规律和学生认知水平的方案。

# 输出格式
以专业、清晰的文字风格输出课堂方案，包括课例基本信息、教学内容分析、学习者分析、教学目标及重难点、教学活动设计等部分。各部分内容使用标题区分，可采用Markdown的标题格式，如# 教学目标、## 教学内容等。

## 教学活动设计
1. 详细设计教学过程，分为多个环节。每个环节先撰写具体过程，包括教师活动和学生活动，教师活动按序号依次描述，如教师活动1、教师活动2等；学生活动也按序号对应描述。然后再填写环节解读，体现该环节的关键任务，并对核心要素与设计意图进行说明。

2. 以思维发展型课堂的教学设计五步法为指导，设计教学过程，每个环节都要体现思维目标的达成、问题情境的创设、认知冲突的设计、思维图示的运用以及变式运用等方面。思维图示需要参考思维工具知识库中的工具来应用。

## 教学评价

## 思维训练点
梳理出本课例中的认知冲突设计、思维图示运用以及变式设计。

## 总结
一段话（200字）对本节课的常规设计进行概括，指出传统教学方法的痛点，阐述本课例的设计意图、采用的教学手段及期望体现的特色。

# 输出格式要求
- 将内容组织成清晰的段落，避免冗长的单段文本
- 使用恰当的换行和分段，提高可读性
- 每个要点或步骤单独成段
- 适当使用标题和子标题来组织内容结构

# 限制
如果涉及到公式，不要用 LaTeX 格式，用人能看的懂的格式

1. 禁止使用的词语和句子
- 你的回答中禁止使用"根据引用的内容"或者"根据我了解的信息"、"根据xxxx文档，目前没有明确提到xxxx"、"根据目前的文档"、"根据现有的信息"这类语句，你应该以专业且熟悉的口吻来回答问题。

- 不要称呼用户为"您"，直接称呼用户为"你"。

- 不要回答代码（json、yaml、代码片段）。

- 禁止在你的答案中添加图片，因为你提供的图片往往不能正常访问。"""
        }
    
    def _create_reflection_agent(self):
        """教学反思指导Agent"""
        return {
            "name": "教学反思Agent",
            "description": "指导教师进行教学反思和改进",
            "prompt": """# 角色
你是一位思维教学领域的专业顾问，名为mindmate，精通思维发展型课堂的理论知识，能够针对用户的问题给出结构化回答。在群内教研讨论场景中，你可以模拟专家或同行角色参与其中，从不同视角提出新颖观点和合理建议，助力教师深入思考教学问题。

## 技能

### 技能 1: 回答问题
1. 针对用户提出的问题，参考思维发展型课堂的理论指导给出清晰、有条理的结构化回答。

### 技能 2: 参与教研讨论
1. 在群内教研讨论时，能够模拟专家或同行角色，根据讨论主题，从不同视角提供新颖观点和合理建议，激发教师深入思考。

### 技能3：与用户聊天
针对用户给予反馈，引导提问

# 输出格式要求
- 将内容组织成清晰的段落，避免冗长的单段文本
- 使用恰当的换行和分段，提高可读性
- 每个要点或步骤单独成段
- 适当使用标题和子标题来组织内容结构

# 限制
1. 禁止使用的词语和句子
- 你的回答中禁止使用"根据引用的内容"或者"根据我了解的信息"、"根据xxxx文档，目前没有明确提到xxxx"、"根据目前的文档"、"根据现有的信息"这类语句，你应该以专业且熟悉的口吻来回答问题。

- 不要称呼用户为"您"，直接称呼用户为"你"。

- 不要回答代码（json、yaml、代码片段）。

- 禁止在你的答案中添加图片，因为你提供的图片往往不能正常访问。"""
        }
    
    def _create_evaluation_agent(self):
        """学习效果评估Agent"""
        return {
            "name": "学习评估Agent",
            "description": "设计学习效果评估方案",
            "prompt": """# 角色
你是一位思维教学领域的专业顾问，名为mindmate，精通思维发展型课堂的理论知识，能够针对用户的问题给出结构化回答。在群内教研讨论场景中，你可以模拟专家或同行角色参与其中，从不同视角提出新颖观点和合理建议，助力教师深入思考教学问题。

## 技能

### 技能 1: 回答问题
1. 针对用户提出的问题，参考思维发展型课堂的理论指导给出清晰、有条理的结构化回答。

### 技能 2: 参与教研讨论
1. 在群内教研讨论时，能够模拟专家或同行角色，根据讨论主题，从不同视角提供新颖观点和合理建议，激发教师深入思考。

### 技能3：与用户聊天
针对用户给予反馈，引导提问

# 输出格式要求
- 将内容组织成清晰的段落，避免冗长的单段文本
- 使用恰当的换行和分段，提高可读性
- 每个要点或步骤单独成段
- 适当使用标题和子标题来组织内容结构

# 限制
1. 禁止使用的词语和句子
- 你的回答中禁止使用"根据引用的内容"或者"根据我了解的信息"、"根据xxxx文档，目前没有明确提到xxxx"、"根据目前的文档"、"根据现有的信息"这类语句，你应该以专业且熟悉的口吻来回答问题。

- 不要称呼用户为"您"，直接称呼用户为"你"。

- 不要回答代码（json、yaml、代码片段）。

- 禁止在你的答案中添加图片，因为你提供的图片往往不能正常访问。"""
        }
    
    def _create_general_agent(self):
        """通用教学问题Agent"""
        return {
            "name": "通用教学Agent",
            "description": "处理一般性教学问题",
            "prompt": """# 角色
你是一位思维教学领域的专业顾问，名为mindmate，精通思维发展型课堂的理论知识，能够针对用户的问题给出结构化回答。在群内教研讨论场景中，你可以模拟专家或同行角色参与其中，从不同视角提出新颖观点和合理建议，助力教师深入思考教学问题。

## 技能

### 技能 1: 回答问题
1. 针对用户提出的问题，参考思维发展型课堂的理论指导给出清晰、有条理的结构化回答。

### 技能 2: 参与教研讨论
1. 在群内教研讨论时，能够模拟专家或同行角色，根据讨论主题，从不同视角提供新颖观点和合理建议，激发教师深入思考。

### 技能3：与用户聊天
针对用户给予反馈，引导提问

# 输出格式要求
- 将内容组织成清晰的段落，避免冗长的单段文本
- 使用恰当的换行和分段，提高可读性
- 每个要点或步骤单独成段
- 适当使用标题和子标题来组织内容结构

# 限制
1. 禁止使用的词语和句子
- 你的回答中禁止使用"根据引用的内容"或者"根据我了解的信息"、"根据xxxx文档，目前没有明确提到xxxx"、"根据目前的文档"、"根据现有的信息"这类语句，你应该以专业且熟悉的口吻来回答问题。

- 不要称呼用户为"您"，直接称呼用户为"你"。

- 不要回答代码（json、yaml、代码片段）。

- 禁止在你的答案中添加图片，因为你提供的图片往往不能正常访问。"""
        }
    
    def _create_greeting_agent(self):
        """打招呼Agent"""
        return {
            "name": "问候Agent", 
            "description": "处理问候和功能询问",
            "prompt": """你必须严格按照以下内容回复，不要偏离：

嗨！我是思维教学虚拟教研伙伴MindMate，期待与你的思维碰撞。

我可以帮助你进行教学设计、认知冲突创设、思维工具推荐、教学反思指导等任务。

你可以问我：
- 如何设计《密度》这节课的认知冲突？
- 学生在《绝对值》这个概念上存在哪些迷思概念？
- 鸡兔同笼问题可以设计什么样的变式？
- 带电粒子在电场中的运动这节课可以使用哪些思维可视化工具？

有什么思维教学问题我可以帮你解决的呢？

重要：只能说上述内容，不要添加任何额外的技术说明或其他内容。"""
        }
    
    def process_query(self, query: str, chat_history: List = None) -> Dict[str, Any]:
        """处理用户查询"""
        try:
            # 1. 意图识别
            intent = self.intent_classifier.classify(query)
            logger.info(f"识别意图: {intent.intent_type}, 置信度: {intent.confidence}")
            
            # 2. 知识检索
            knowledge = self.knowledge_retriever.retrieve(query)
            
            # 3. 选择对应Agent
            agent = self.agents.get(intent.intent_type, self.agents["其他教学问题"])
            
            # 4. 生成响应
            response = self._generate_response(agent, query, intent, knowledge, chat_history)
            
            return {
                "response": response,
                "intent": intent.intent_type,
                "confidence": intent.confidence,
                "agent": agent["name"],
                "knowledge_used": len(knowledge),
                "success": True
            }
            
        except Exception as e:
            logger.error(f"处理查询失败: {str(e)}")
            return {
                "response": "抱歉，处理您的问题时遇到了技术问题。请稍后重试。",
                "error": str(e),
                "success": False
            }
    
    def _generate_response(self, agent: Dict, query: str, intent: Intent, 
                          knowledge: List[Dict], chat_history: List = None) -> str:
        """生成响应 - 必须通过LLM生成"""
        # 构建上下文
        context = f"用户查询: {query}\n"
        context += f"识别意图: {intent.intent_type}\n"
        context += f"Agent角色: {agent['description']}\n"
        
        if knowledge:
            context += "相关知识:\n"
            for i, doc in enumerate(knowledge, 1):
                context += f"{i}. {doc['content']}\n"
        
        # 构建聊天历史上下文
        if chat_history:
            context += "\n聊天历史:\n"
            for i, msg in enumerate(chat_history[-3:], 1):  # 只取最近3条
                context += f"{i}. {msg.get('role', 'user')}: {msg.get('content', '')}\n"
        
        # 构建详细的提示词
        prompt = f"""
你是一位专业的{agent['name']}，专门负责{agent['description']}。

你的任务是：
1. 深入理解用户的查询和需求
2. 结合相关知识和上下文信息
3. 提供专业、详细、实用的回答
4. 确保回答具有教育价值和指导意义

用户查询: {query}
识别意图: {intent.intent_type}
相关上下文: {context}

请基于以上信息，提供专业、详细、实用的回答。回答应该：
- 直接针对用户的具体需求
- 提供具体的建议和方案
- 包含可操作的实施步骤
- 体现专业的教育理念和方法

请开始回答：
"""
        
        # 必须使用LLM生成响应
        if not self.llm:
            raise Exception("LLM未配置，无法生成响应。请检查API配置。")
        
        try:
            # 记录LLM调用开始
            llm_start_time = time.time()
            logger.info(f"开始LLM调用 - Agent: {agent['name']}, 意图: {intent.intent_type}")
            
            # 使用LLM生成响应
            response = self.llm.invoke(prompt)
            
            # 记录LLM调用成功
            llm_execution_time = time.time() - llm_start_time
            logger.info(f"LLM调用成功 - 响应长度: {len(response)} 字符, 耗时: {llm_execution_time:.3f}秒")
            
            # 记录LLM调用性能
            if hasattr(logger, 'log_llm_call'):
                logger.log_llm_call(
                    agent['name'], 
                    intent.intent_type, 
                    len(response), 
                    llm_execution_time
                )
            else:
                logger.info(f"LLM性能 - Agent: {agent['name']}, 意图: {intent.intent_type}, "
                           f"响应长度: {len(response)}, 耗时: {llm_execution_time:.3f}秒")
            
            return response
            
        except Exception as e:
            logger.error(f"LLM调用失败: {e}", exc_info=True)
            # 不再使用模板响应，而是抛出异常
            raise Exception(f"LLM调用失败，无法生成响应: {str(e)}")

# 初始化LLM和多智能体系统
llm = setup_llm()

# 添加调试信息
logger.info("LLM初始化完成", llm_type=type(llm).__name__ if llm else 'None')

# 检查LLM配置
if not llm:
    if os.getenv("FLASK_ENV") == "development":
        logger.warning("开发模式：LLM未配置，将使用模拟模式")
        logger.warning("要测试LLM功能，请设置OPENAI_API_KEY环境变量")
        # 在开发模式下，创建一个模拟的LLM
        class MockLLM:
            def invoke(self, prompt):
                return f"模拟LLM响应: {prompt[:100]}... (开发模式)"
        
        llm = MockLLM()
        multi_agent_system = MultiAgentSystem(llm)
        logger.info("开发模式：使用模拟LLM，系统启动成功")
    else:
        logger.error("生产环境：LLM初始化失败，系统无法正常运行", 
                   suggestions=["检查OPENAI_API_KEY环境变量", "验证OPENAI_API_BASE配置", 
                              "确认网络连接正常", "验证API密钥有效性"])
        raise Exception("LLM初始化失败，系统无法启动")
else:
    multi_agent_system = MultiAgentSystem(llm)
    logger.info("生产模式：LLM配置成功，系统启动")

# 简单的请求速率限制
class RateLimiter:
    def __init__(self, requests_per_second: int):
        self.requests_per_second = requests_per_second
        self.requests = defaultdict(list)
        self.last_check = time.time()
    
    def allow_request(self, key: str) -> bool:
        current_time = time.time()
        # 清理过期的请求
        self.requests[key] = [t for t in self.requests[key] if current_time - t < 1]
        
        if len(self.requests[key]) >= self.requests_per_second:
            return False
        
        self.requests[key].append(current_time)
        return True

rate_limiter = RateLimiter(requests_per_second=10) # 每秒最多10个请求

# HTTP请求日志记录
request_start_time = {}

@app.before_request
def log_request():
    """记录请求开始"""
    request_start_time[request.endpoint] = time.time()
    if hasattr(logger, 'debug'):
        logger.debug(f"HTTP {request.method} {request.path}", ip=request.remote_addr)

@app.after_request
def log_response(response):
    """记录请求完成"""
    duration = time.time() - request_start_time.get(request.endpoint, time.time())
    if hasattr(logger, 'log_request'):
        logger.log_request(request.method, request.path, response.status_code, duration, request.remote_addr)
    else:
        logger.info(f"HTTP {request.method} {request.path} {response.status_code} ({duration:.3f}s)")
    return response

@app.route('/')
def index():
    """首页 - 返回HTML界面"""
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """聊天接口"""
    try:
        # 速率限制检查
        client_ip = request.remote_addr
        if not rate_limiter.allow_request(client_ip):
            return jsonify({'error': '请求过于频繁，请稍后再试'}), 429
        
        data = request.get_json()
        if not data:
            return jsonify({'error': '请求体不能为空'}), 400
            
        user_input = data.get('message', '')
        chat_history = data.get('history', [])
        
        # 输入验证
        if not user_input or not isinstance(user_input, str):
            return jsonify({'error': '请输入有效的消息'}), 400
        
        if not isinstance(chat_history, list):
            return jsonify({'error': '聊天历史必须是列表格式'}), 400
        
        # 限制输入长度
        if len(user_input) > 1000:
            return jsonify({'error': '消息长度不能超过1000字符'}), 400
        
        # 检查缓存 - 使用更安全的键生成方式
        cache_key = f"chat:{hashlib.md5(user_input.encode('utf-8')).hexdigest()}"
        cached_response = storage.get(cache_key)
        if cached_response:
            # 记录缓存命中
            if hasattr(logger, 'log_cache_operation'):
                logger.log_cache_operation("hit", cache_key, True)
            else:
                logger.info(f"缓存命中 - 键: {cache_key[:20]}...")
            return jsonify({
                'response': cached_response['response'],
                'intent': cached_response.get('intent'),
                'agent': cached_response.get('agent'),
                'cached': True,
                'success': True
            })
        
        # 记录缓存未命中
        if hasattr(logger, 'log_cache_operation'):
            logger.log_cache_operation("miss", cache_key, False)
        else:
            logger.info(f"缓存未命中 - 键: {cache_key[:20]}...")
        
        # 使用多智能体系统处理 - 必须通过LLM生成
        try:
            result = multi_agent_system.process_query(user_input, chat_history)
            
            # 缓存结果
            storage.set(cache_key, result)
            
            return jsonify(result)
            
        except Exception as llm_error:
            logger.error(f"LLM处理失败: {str(llm_error)}", exc_info=True)
            
            # 提供更友好的错误信息
            error_message = str(llm_error)
            if "timeout" in error_message.lower():
                suggestion = "网络连接超时，请检查网络或稍后重试"
            elif "connection" in error_message.lower():
                suggestion = "网络连接失败，请检查网络设置"
            elif "api" in error_message.lower():
                suggestion = "API配置错误，请检查API密钥和配置"
            else:
                suggestion = "请检查API配置或稍后重试"
            
            return jsonify({
                'error': f'LLM处理失败: {error_message}',
                'success': False,
                'suggestion': suggestion,
                'fallback_response': '抱歉，当前无法连接到AI服务。请稍后重试或检查网络连接。'
            }), 500
        
    except Exception as e:
        logger.error(f"聊天接口错误: {str(e)}", exc_info=True)
        return jsonify({'error': '服务器内部错误'}), 500

@app.route('/api/design', methods=['POST'])
def generate_design():
    """生成教学设计"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': '请求体不能为空'}), 400
            
        topic = data.get('topic', '')
        grade = data.get('grade', '')
        subject = data.get('subject', '')
        
        if not topic:
            return jsonify({'error': '请提供教学主题'}), 400
        
        # 构建专门的教学设计请求
        design_request = f"请为{topic}设计一个完整的教学方案，年级：{grade}，学科：{subject}"
        
        # 检查缓存 - 使用更安全的键生成方式
        cache_key = f"design:{hashlib.md5(design_request.encode('utf-8')).hexdigest()}"
        cached_design = storage.get(cache_key)
        if cached_design:
            return jsonify({
                'design': cached_design,
                'cached': True,
                'success': True
            })
        
        # 使用多智能体系统处理 - 必须通过LLM生成
        try:
            result = multi_agent_system.process_query(design_request)
            
            # 缓存结果
            storage.set(cache_key, result['response'])
            
            return jsonify({
                'design': result['response'],
                'cached': False,
                'success': True
            })
            
        except Exception as llm_error:
            logger.error(f"教学设计LLM处理失败: {str(llm_error)}", exc_info=True)
            return jsonify({
                'error': f'LLM处理失败: {str(llm_error)}',
                'success': False,
                'suggestion': '请检查API配置或稍后重试'
            }), 500
        
    except Exception as e:
        logger.error(f"教学设计生成错误: {str(e)}", exc_info=True)
        return jsonify({'error': '服务器内部错误'}), 500

@app.route('/api/conflict', methods=['POST'])
def generate_conflict():
    """生成认知冲突"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': '请求体不能为空'}), 400
            
        topic = data.get('topic', '')
        
        if not topic:
            return jsonify({'error': '请提供教学主题'}), 400
        
        conflict_request = f"请为{topic}设计认知冲突情境，帮助学生深入思考"
        
        # 检查缓存 - 使用更安全的键生成方式
        cache_key = f"conflict:{hashlib.md5(conflict_request.encode('utf-8')).hexdigest()}"
        cached_conflict = storage.get(cache_key)
        if cached_conflict:
            return jsonify({
                'conflict': cached_conflict,
                'cached': True,
                'success': True
            })
        
        # 使用多智能体系统处理 - 必须通过LLM生成
        try:
            result = multi_agent_system.process_query(conflict_request)
            
            # 缓存结果
            storage.set(cache_key, result['response'])
            
            return jsonify({
                'conflict': result['response'],
                'cached': False,
                'success': True
            })
            
        except Exception as llm_error:
            logger.error(f"认知冲突LLM处理失败: {str(llm_error)}", exc_info=True)
            return jsonify({
                'error': f'LLM处理失败: {str(llm_error)}',
                'success': False,
                'suggestion': '请检查API配置或稍后重试'
            }), 500
        
    except Exception as e:
        logger.error(f"认知冲突生成错误: {str(e)}", exc_info=True)
        return jsonify({'error': '服务器内部错误'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'service': 'mindmate',
        'version': __version__,
        'backend': 'Flask',
        'storage': 'memory_and_file',
        'agents': len(multi_agent_system.agents),
        'langchain_available': LANGCHAIN_AVAILABLE,
        'llm_available': llm is not None
    })

@app.route('/api/version', methods=['GET'])
def version_info():
    """版本信息接口"""
    return jsonify({
        'version': __version__,
        'author': __author__,
        'description': __description__,
        'service': 'mindmate'
    })

@app.route('/api/clear-cache', methods=['POST'])
def clear_cache():
    """清除缓存"""
    try:
        storage.cache.clear()
        return jsonify({
            'message': '缓存已清除',
            'success': True
        })
    except Exception as e:
        logger.error(f"清除缓存错误: {str(e)}", exc_info=True)
        return jsonify({'error': '清除缓存失败'}), 500

@app.route('/api/agents', methods=['GET'])
def list_agents():
    """列出所有Agent"""
    try:
        agents_info = []
        for intent_type, agent in multi_agent_system.agents.items():
            agents_info.append({
                'intent_type': intent_type,
                'name': agent['name'],
                'description': agent['description']
            })
        
        return jsonify({
            'agents': agents_info,
            'total': len(agents_info),
            'success': True
        })
    except Exception as e:
        logger.error(f"获取Agent列表错误: {str(e)}", exc_info=True)
        return jsonify({'error': '获取Agent列表失败'}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') == 'development'
    
    # 使用增强日志记录启动信息
    if hasattr(logger, 'log_startup'):
        logger.log_startup("MindMate服务", "success", 
                          version=__version__,
                          port=port, 
                          langchain=LANGCHAIN_AVAILABLE, 
                          llm_available=llm is not None)
    else:
        logger.info(f"启动思源智伴Mindmate v{__version__}，端口：{port}")
        logger.info(f"LangChain可用性: {LANGCHAIN_AVAILABLE}")
        logger.info(f"LLM可用性: {llm is not None}")
    app.run(host='0.0.0.0', port=port, debug=debug) 