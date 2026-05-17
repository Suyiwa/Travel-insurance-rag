# 旅平險 AI 專員

> 基於 RAG（Retrieval-Augmented Generation）技術的旅遊平安險文件檢索系統



---

## 專案概述

本系統透過 RAG 架構，讓使用者能以自然語言詢問保險合約內容，AI 專員會**引用合約條文**回答，避免 LLM 幻覺，確保資訊正確性。

**核心技術鏈結：**
```
PDF 合約 → 解析 → 分塊 (Chunking) → 語意向量化 (Embedding)
→ FAISS 向量資料庫 → 語意檢索 → Groq LLM 生成含 Citation 的回答
```

---

## 系統架構

```
travel_insurance_rag/
├── agent.py              # 主程式（互動式問答 CLI）
├── evaluate.py           # 評估腳本（忠實度、Baseline、Citation 與相似度分析）
├── demo.py               # Demo 模式（合成資料，不需真實 PDF）
├── 補充.ipynb            # 補充流程紀錄（安裝、環境設定、實際執行測試）
├── requirements.txt      # 套件需求
├── data/                 # 放置保險合約 PDF
├── vector_store/         # 自動生成的向量索引（git ignore）
├── chat_history.jsonl    # 對話紀錄
└── src/
    └── rag_pipeline.py   # 核心 RAG Pipeline
```

---

## 快速開始

### 1. 安裝套件
```bash
pip install -r requirements.txt
```

### 2. 設定 Groq API Key（免費）
```bash
export GROQ_API_KEY="your-groq-api-key-here"
# 免費取得：https://console.groq.com
```

> 也可選用 Anthropic 或 OpenAI：
> ```bash
> export ANTHROPIC_API_KEY="..."   # 選用
> export OPENAI_API_KEY="..."      # 選用
> ```

### 3a. Demo 模式（不需要真實 PDF）
```bash
python demo.py
```

### 3b. 使用真實保險合約
```bash
cp your_contract.pdf data/
python agent.py --build --pdf data/your_contract.pdf
python agent.py
```

### 4. 指定模型
```bash
python agent.py --model mixtral-8x7b-32768   # Groq Mixtral（長文）
python agent.py --model claude-opus-4-5      # Claude（需 ANTHROPIC_API_KEY）
python agent.py --list-models                # 列出所有可用模型
```


---

## 補充檔案流程步驟

補充檔案主要記錄專案從環境安裝、API 設定到模型執行的實際操作流程，可作為 README 快速開始以外的實作補充。

### 1. 安裝專案所需套件

若未使用 `requirements.txt`，可依照補充檔案中的流程個別安裝核心套件：

```bash
pip install pdfplumber sentence-transformers faiss-cpu groq anthropic openai numpy
```

其中 `pdfplumber` 用於 PDF 解析，`sentence-transformers` 用於 Embedding 向量化，`faiss-cpu` 用於建立向量索引，`groq`、`anthropic`、`openai` 則提供不同 LLM API 的呼叫能力。

### 2. 切換至專案資料夾

```bash
cd travel_insurance_rag_groq
```

若專案資料夾名稱不同，請改成實際的專案目錄名稱。

### 3. 設定 API Key

使用 Groq 作為主要 LLM 時，需先設定環境變數。請勿將真實 API Key 寫入 README 或提交到 GitHub，建議使用下列佔位格式：

```bash
export GROQ_API_KEY="your-groq-api-key-here"
export OPENAI_BASE_URL="https://api.groq.com/openai/v1"
```

Windows PowerShell 可使用：

```powershell
$env:GROQ_API_KEY="your-groq-api-key-here"
$env:OPENAI_BASE_URL="https://api.groq.com/openai/v1"
```

### 4. 建立保單 PDF 向量索引

將旅平險 PDF 放入專案資料夾或 `data/` 資料夾後，執行：

```bash
python agent.py --build --pdf data/your_contract.pdf
```

系統會透過 `pdfplumber` 擷取 PDF 文字與表格內容，接著進行 chunking、Embedding 向量化，並使用 FAISS 建立可供後續檢索的向量索引。

### 5. 啟動 AI 問答系統

建立索引後，即可啟動互動式問答：

```bash
python agent.py --model llama-3.3-70b-versatile
```

使用者輸入旅平險相關問題後，系統會先從 FAISS 中檢索最相關的保單條文，再交由 LLM 生成含 Citation 的回答。

### 6. 執行系統測試與驗證

完成建置後，可使用 `evaluate.py` 檢查回答是否忠於保單內容，並比較 RAG 與 Baseline 的差異：

```bash
python evaluate.py --mode faithfulness
python evaluate.py --mode comparison
python evaluate.py --mode all
```

---

## 評估方法

```bash
python evaluate.py --mode faithfulness   # 忠實度測試
python evaluate.py --mode comparison     # 與 Baseline 比較
python evaluate.py --mode all            # 全部評估
```

| 指標 | 說明 |
|------|------|
| 忠實度分數 | 回答是否僅引用合約內容（0~1） |
| Citation 數 | 回答中標注條文來源的次數 |
| 最高相似度 | 檢索到的最相關 chunk 分數 |
| 改善幅度 | RAG vs Baseline 忠實度差距 |

---

## 核心設計決策

### PDF 解析策略
- 使用 `pdfplumber` 同時提取**文字**與**表格**
- 表格轉換為結構化文字，避免理賠金額資訊遺失

### Chunking 策略
- 優先在段落邊界切割，保持語意完整
- `chunk_size=400`、`chunk_overlap=80`

### Embedding 模型
- `paraphrase-multilingual-MiniLM-L12-v2`：支援中英文混合語料
- L2 正規化後使用內積作為相似度

### FAISS 索引
- `IndexFlatIP`：精確搜索，適合中小型文件庫

---

## 開發環境與工具鏈

### 開發環境
- Python 3.10+
- macOS / Linux / Windows（建議可使用 WSL）
- 記憶體需求：建立索引約 2GB，問答約 1GB

### 程式開發工具
使用 Python 作為主要開發語言，搭配 VS Code / 終端機執行系統。主要程式包含 `agent.py`、`src/rag_pipeline.py` 與 `evaluate.py`，分別負責互動式問答、RAG Pipeline 與系統評估。

### PDF 解析工具
使用 `pdfplumber` 解析旅平險 PDF，擷取文字與表格內容。表格會被轉換為結構化文字，以避免理賠金額、條款限制或保險範圍等資訊在解析過程中遺失。

### Embedding 向量化工具
使用 `sentence-transformers`，搭配 `paraphrase-multilingual-MiniLM-L12-v2` 模型，將保單條文與分塊後的文字內容轉換成語意向量，使系統能理解中文保單語句與使用者問題之間的語意關係。

### 向量資料庫
使用 FAISS 建立向量索引，讓系統能快速搜尋與問題最相關的保單條文。本專案採用適合中小型文件庫的精確檢索方式，提升回覆時引用條文的準確性。

### LLM 回答生成
主要使用 Groq API 的 `llama-3.3-70b-versatile` 模型生成回答，同時保留 Anthropic Claude 與 OpenAI GPT 作為備選模型。回答生成前會先進行語意檢索，並要求模型依據檢索到的條文內容回答，以降低幻覺風險。

### 系統測試與驗證
使用 `evaluate.py` 進行忠實度測試、Baseline 比較、Citation 數量與相似度分析，確認系統回答是否確實依據保單內容產生，並比較 RAG 架構相較於一般 LLM 回答的改善幅度。

### 成果管理
使用 GitHub / README 整理專案架構、執行方式、工具鏈與評估方法。README 負責呈現系統用途、安裝流程、執行指令、補充檔案流程與核心技術設計，方便後續維護與報告展示。

### 工具鏈總覽

| 類別 | 使用工具 | 用途 |
|------|----------|------|
| 開發語言 | Python | 主要系統開發與資料處理 |
| 開發工具 | VS Code / 終端機 | 編輯、執行與測試程式 |
| PDF 解析 | `pdfplumber` | 擷取保單 PDF 文字與表格 |
| Embedding | `sentence-transformers` + `paraphrase-multilingual-MiniLM-L12-v2` | 將條文轉為語意向量 |
| 向量資料庫 | FAISS | 建立向量索引與語意檢索 |
| LLM 主要模型 | Groq API + `llama-3.3-70b-versatile` | 生成含 Citation 的回答 |
| LLM 備選模型 | Anthropic Claude / OpenAI GPT | 作為替代回答模型 |
| 系統評估 | `evaluate.py` | 忠實度、Baseline、Citation 與相似度分析 |
| 成果管理 | GitHub / README | 專案架構、流程與成果紀錄 |

---

## 授權條款

本專案採用 MIT License 授權。您可以自由地使用、修改及分發本程式碼，但須保留原作者之版權聲明。

## 免責聲明

本工具僅作為「生成式 AI」課程之教學實作與學術研究參考，主要用於展示 RAG（Retrieval-Augmented Generation）技術在旅遊平安險文件檢索與問答上的應用，不構成任何形式的保險建議、理賠承諾、法律意見或金融商品推薦。

本系統回答內容係依據使用者提供之旅平險 PDF 文件，透過 pdfplumber 進行文字與表格解析，並搭配 Embedding、FAISS 向量檢索與 LLM 生成回答。由於 PDF 解析、語意檢索與生成式 AI 回答仍可能受到文件格式、條文切分、模型判斷與檢索結果影響，系統輸出內容可能存在遺漏、誤判或解讀不完整之情形，不保證其即時性、完整性與絕對正確性。

使用者在進行保險投保、理賠申請或其他相關決策前，應以保險公司正式公告之保單條款、契約文件與客服／業務人員說明為準，必要時亦應諮詢專業保險顧問或法律專業人士。

## 小組成員
* **余沛達** (411770265)：RAG 系統邏輯設計、AI 問答流程規劃 
* **蘇靖文** (411770323)：程式初版開發、GitHub 版本控管
* **黃國維** (411770364)：Prompt 與回覆規則設計、旅平險文件內容整理
* **陳芊羽** (411770414)：系統測試與評估、技術報告撰寫
