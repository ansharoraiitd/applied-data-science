"""
jd_corpus.py
WHAT THIS DOES:
Real corpus of job descriptions from your own campus placement season.
Used across Week 1 (NLP) for topic modeling, multi-label classification,
and transformer fine-tuning. Each entry: title, combined description+skillset
text, and hand-labeled skill tags used later for multi-label classification.
"""

JD_CORPUS = [
    {
        "title": "Data Scientist - Accertify",
        "text": "Deliver fraud prevention solutions. Understand drivers of fraud. Drive modeling innovation using machine learning AI techniques. Feature engineering to improve model risk discrimination. Gradient Boosting Machines Deep Learning Unsupervised Techniques Decision Trees. Advanced Statistical Techniques AUC GINI Precision Recall. Knowledge of R Python PySpark SAS SQL.",
        "tags": ["fraud", "classical_ml", "sql", "statistics"],
    },
    {
        "title": "Analyst 2 Data Science - Accordion",
        "text": "Complex cross-functional analytical research projects using advanced computational machine learning deep learning algorithms. Develop proprietary algorithms for complex business problems handling structured unstructured data. Random Forests SVM Neural Networks. Recommendation systems NLP big data frameworks Hadoop Spark.",
        "tags": ["classical_ml", "deep_learning", "nlp", "big_data"],
    },
    {
        "title": "Data Scientist 1 - Navi",
        "text": "Lending Collections KYC UPI Growth Ads recommendation applying machine learning deep learning GenAI techniques. Computer vision tabular data natural language processing speech recognition. Python SQL pyspark scala pandas scikit-learn TensorFlow PyTorch.",
        "tags": ["deep_learning", "nlp", "computer_vision", "genai", "sql"],
    },
    {
        "title": "Applied Data Scientist - Honda",
        "text": "Advanced safety autonomous driving systems. Analyze real world test data probe data sensing data simulations. Advanced analytics automation ML and Gen AI techniques for intelligent data analysis. VLM LLM RAG pipeline Agentic frameworks LangChain CrewAI MCP. Sentiment Analysis Predictive Analysis.",
        "tags": ["genai", "llm", "rag", "sensor_data"],
    },
    {
        "title": "Data Scientist I - McKinsey QuantumBlack",
        "text": "Build complex innovative ML systems accelerate AI work. PySpark PyData Airflow Databricks Kedro Dask RAPIDS Docker Kubernetes AWS GCP Azure. Advanced machine learning statistical methods GenAI application development RAG Agentic flows API integration orchestration LangChain CrewAI AutoGen.",
        "tags": ["big_data", "cloud", "genai", "rag", "mlops"],
    },
    {
        "title": "Management Trainee Data Science Analytics - American Express",
        "text": "Risk fraud marketing decision science analytics AI ML models. Underwriting creditworthiness customer management dynamic lending decisions fraud prevention customer experience loyalty engagement digital platforms AI Labs finance analytics independent risk management. Python Hive PySpark advanced Machine Learning Deep Learning AI algorithms.",
        "tags": ["fraud", "classical_ml", "deep_learning", "big_data"],
    },
    {
        "title": "Data Scientist - Aviso",
        "text": "Machine Learning models solving hard real world enterprise problems architecting scalable infrastructure. Feature engineering text image speech processing. NLP models large scale datasets advanced NLP ML deep learning DL techniques. Social graph sales data matching sales activity Conversational intelligence platform NLP Deep Learning Computer Vision.",
        "tags": ["nlp", "deep_learning", "computer_vision"],
    },
    {
        "title": "Associate Software Engineer Data Science - CBRE",
        "text": "Real estate data driven insights generative AI retrieval augmented generation RAG large language models LLMs. Predictive modeling property values rental yields demand forecasting. GenAI LLMs RAG techniques text data automate content creation. SQL NoSQL databases MSSQL Postgres Snowflake Azure AWS GCP k-NN Naive Bayes SVM Decision Forests Tableau PowerBI.",
        "tags": ["genai", "llm", "rag", "sql", "forecasting"],
    },
    {
        "title": "Data Scientist IC2 - Microsoft",
        "text": "Design develop program methods processes systems consolidate analyze unstructured diverse big data sources actionable insights. Interact product service teams identify questions hypotheses data analysis experiments. SQL Python linear regression multiple regression decision tree building neural network generation support machines.",
        "tags": ["big_data", "classical_ml", "sql", "experimentation"],
    },
    {
        "title": "Engineer Data Science - Eaton",
        "text": "Design development ML AI algorithms power management problems. Deep learning Machine learning models for engineering applications time series modeling anomaly detection root cause analysis diagnostics prognostics pattern detection data mining. Bayesian networks hypothesis testing Azure ML Pipeline Databricks MLFlow optimization techniques dynamic programming particle swarm optimization.",
        "tags": ["time_series", "anomaly_detection", "mlops", "statistics"],
    },
    {
        "title": "Junior Data Scientist - Cobblestone Energy",
        "text": "Energy trading European Gas Power Emissions markets deep analytics advanced data science agile technology. Data Preparation collect clean structure large datasets market fundamental operational sources. Forecasting Modeling predictive models wind generation demand trading strategies. Strategy Research prototype back test refine data driven trading ideas AI Accelerated Workflows LLMs agentic frameworks EDA synthetic data. Pandas NumPy SQL Matplotlib Seaborn time series machine learning libraries cloud based data platforms.",
        "tags": ["time_series", "forecasting", "trading", "experimentation", "genai"],
    },
    {
        "title": "Data Science - WinZO",
        "text": "Recommender systems computer vision social network analysis churn prediction fraud detection image processing recommendation systems user segmentation. Interpret data analyze results statistical techniques A B experiments identify growth levers measure impact statistically. Classical ML Python SQL Big data tools CV DL.",
        "tags": ["recommenders", "fraud", "experimentation", "computer_vision"],
    },
    {
        "title": "Data Scientist I - Meesho",
        "text": "Fraud detection inventory optimisation platform vernacularisation. Recommender systems ranking algorithms user behavior computer vision seller tools smart product listings predict demand patterns key business metrics identify prevent fraud real time data optimize ad tech monetization algorithms.",
        "tags": ["recommenders", "fraud", "computer_vision", "forecasting"],
    },
    {
        "title": "Data Scientist - Publicis Sapient",
        "text": "Spot define data science opportunities client interactions machine learning statistical analysis algorithms. Customer segmentations media advertising optimization solutions developing recommender systems fraud analytics personalization systems forecasting. Hadoop Spark map reduce cloud platforms Reinforcement Learning.",
        "tags": ["recommenders", "fraud", "forecasting", "big_data"],
    },
    {
        "title": "Data Scientist - Neuron7.ai",
        "text": "Service Intelligence platform structured unstructured data expert insights service predictions. Advanced statistical machine learning models complex datasets. Python R SQL pandas scikit-learn PyTorch TensorFlow LLMs GenAI RAG BERT feature engineering data wrangling.",
        "tags": ["nlp", "llm", "rag", "sql"],
    },
    {
        "title": "Associate Data Scientist - Kotak Data Labs",
        "text": "Acquisition Engagement Retention driving marketing strategies risk scorecards behavioral models banking business. AI ML DL techniques regression classification clustering tree based algorithms support vector machine neural networks recommender system attribution modelling feature engineering.",
        "tags": ["classical_ml", "recommenders", "banking"],
    },
    {
        "title": "Data Scientist Gas Turbine Applications - GE",
        "text": "Analyze large datasets sensor test data. ML models anomaly detection performance prediction failure forecasting. Digital twin development deployment predictive modeling physics informed ML signal processing gas turbine components Python NumPy Pandas SciPy scikit-learn R MATLAB.",
        "tags": ["anomaly_detection", "sensor_data", "time_series", "forecasting"],
    },
    {
        "title": "Trainee Technology Data Scientist - Fresher role",
        "text": "AI Machine Learning fresher generative AI agentic AI applications senior mentorship. Basic AI ML concepts data preparation model building evaluation. Linear algebra probability statistics AI ML libraries NumPy Pandas scikit-learn TensorFlow PyTorch Hugging Face LangChain OpenAI APIs.",
        "tags": ["genai", "statistics", "classical_ml"],
    },
    {
        "title": "Data Scientist Machine Learning Engineer",
        "text": "AI solutions generative AI cutting edge AI models capabilities. Deep understanding AI technologies latest trends. Design build state of the art AI solutions research evaluation advanced AI techniques evaluation metrics generative AI outputs. Machine learning deep learning generative AI techniques TensorFlow PyTorch.",
        "tags": ["genai", "deep_learning"],
    },
    {
        "title": "Senior Associate Data Science - Publicis Sapient L1",
        "text": "Educate teams conceptual models problem solving machine learning realm translate goals objectives data driven solutions. Marketing tactics optimization metrics campaigns customer segmentations media advertising recommender systems fraud analytics personalization forecasting Hadoop Spark NoSQL MongoDB Cassandra HBase Reinforcement Learning.",
        "tags": ["recommenders", "forecasting", "big_data"],
    },
    {
        "title": "Data Scientist - S&P Global Collection Platforms AI",
        "text": "ML powered products natural language understanding data extraction information retrieval data sourcing. Large language models prompt engineering fine tuning embedding based retrieval NER table extraction OCR GNN. Airflow Redis Flask Django FastAPI R-Shiny Dash Streamlit transformers Hugging Face.",
        "tags": ["nlp", "llm", "rag", "mlops"],
    },
    {
        "title": "Data Scientist - Meesho Data Labs (fraud focus)",
        "text": "Analyzing data R Python SQL Tableau Hadoop actionable insights AI machine learning algorithms identifying patterns trends. Random Forest Logistic regression Generative AI models GPT Mixtral Claude BERT fine tune develop APIs SDKs AI model integration AWS SageMaker GCP Azure ML CI CD pipelines.",
        "tags": ["genai", "big_data", "mlops", "classical_ml"],
    },
    {
        "title": "Data Scientist - Urban Mobility GIS",
        "text": "AI ML models GPS mobility data telematics signals GIS datasets urban infrastructure. Predictive prescriptive analytics traffic flow demand forecasting route optimization multimodal transport planning next location prediction transformers Markov Chains sequence modeling geospatial analytics pipelines reinforcement learning graph based approaches.",
        "tags": ["forecasting", "time_series", "deep_learning", "genai"],
    },
    {
        "title": "AI Engineer Data Scientist - Airline LAB37",
        "text": "Agentic AI autonomous adaptable AI software engineering machine learning production grade AI applications. Deep learning Feedforward Neural Networks CNNs LSTMs GANs model optimization TensorRT ONNX Triton Inference Server NLP Computer Vision.",
        "tags": ["deep_learning", "nlp", "computer_vision", "mlops"],
    },
    {
        "title": "Data Science Engineer I - Tanla",
        "text": "Messaging telecom enterprise communication AI powered models real time. Explore analyze data engineer features build predictive models NLP LLM projects intent detection message routing summarization generative AI fine tune evaluate deploy monitor models scalable APIs automation workflows real time data pipelines.",
        "tags": ["nlp", "llm", "genai", "mlops"],
    },
    {
        "title": "Associate Data Scientist - United Airlines Ai",
        "text": "Innovate transform solve complex business problems advanced analytics AI ML powered solutions automate business processes drive incremental revenue boost customer engagement. Bagging Decision Trees Random Forest Boosting XGBoost GBM Clustering KMeans probability statistics machine learning algorithms.",
        "tags": ["classical_ml", "statistics", "mlops"],
    },
]