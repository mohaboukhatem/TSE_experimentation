#optuna a donné 16 clusters apres que jai essayé de generer les partitions jai eu un warning que je ne peux pas generer 16
#ConvergenceWarning: Number of distinct clusters (8) found smaller than n_clusters (16). Possibly due to duplicate points in X.
#   return fit_method(estimator, *args, **kwargs)

kmeans_clusters = {
    "partition_1": {"classes": ['InitialClientCreate', 'MLFlowConfig', 'PostgresDatabaseConfig', 'Prediction', 'PredictionStorage', 'RabbitMQConfig', 'StockPrice', 'UserPrincipalContextModelSnapshot']},
    "partition_2": {"classes": ['AllFeatureSelector', 'BaseDataProcessor', 'DataCleaner', 'DataConfig', 'DataNormalizer', 'DataProcessingService', 'DataService', 'DataSplitter', 'FeatureBuilder', 'FeatureSelectionStrategy', 'FeatureSelector', 'InputFormatter', 'InputFormatterStrategy', 'ModelConfig', 'NumpyOutputFormatter', 'OHLCVFeatureSelector', 'OutputFormatter', 'OutputFormatterStrategy', 'PandasSeriesFormatter', 'PreprocessingConfig', 'ProcessedData', 'ProphetFeatureSelector', 'ProphetInputFormatter', 'ProphetOutputFormatter', 'ScalerFactory', 'ScalerFactory', 'ScalerManager', 'SeasonalFeatureSelector', 'SequenceInputFormatter', 'TechnicalAnalysisFeatureSelector', 'XGBoostInputFormatter']},
    "partition_3": {"classes": ['ApiService', 'AuthApi', 'AuthController', 'AuthServer', 'BaseAPI', 'BaseAPI', 'BaseAPI', 'BaseAPI', 'Configuration', 'Configuration', 'DirectDisplayResponse', 'ErrorResponse', 'HealthResponse', 'MetaInfo', 'ModelListMlflowResponse', 'ModelListResponse', 'ModelMetadataResponse', 'ModelMlflowInfo', 'NewsAnalysisResponse', 'PortfolioApi', 'PredictionResponse', 'PredictionsResponse', 'Program', 'RequiredError', 'RequiredError', 'StockApi', 'StockDataResponse', 'StocksListDataResponse', 'TimeApi', 'TrainingTasksResponse', 'TrainingTrainersResponse', 'UserApi', 'UsersApi']},
    "partition_4": {"classes": ['BaseModel', 'BaseTrainer', 'EvaluationService', 'LSTMModel', 'LSTMTrainer', 'Metrics', 'ModelMetadata', 'ModelRegistry', 'NewsService', 'ProphetModel', 'ProphetTrainer', 'TrainingResponse', 'TrainingService', 'XGBoostModel', 'XGBoostTrainer']},
    "partition_5": {"classes": ['APIConfig', 'BaseService', 'CommandDispatcher', 'Config', 'Configuration', 'Configuration', 'DataUpdateResponse', 'EmojiFilter', 'ModelInfo', 'ModelVersionInfo', 'NewsDataResponse', 'QueryDispatcher', 'RequiredError', 'RequiredError', 'SimpleConversationMemory', 'StockItem', 'TrainingTask', 'VisualizationService']},
    "partition_6": {"classes": ['BaseSaver', 'JoblibSaver', 'KerasSaver']},
    "partition_7": {"classes": ['TrainingStatusResponse']},
    "partition_8": {"classes": ['ChatbotService', 'ConfidenceCalculator', 'ConfidenceCalculatorStrategy', 'DeploymentService', 'LSTMConfidenceCalculator', 'LSTMPredictor', 'MLflowModelManager', 'MonitoringConfig', 'MonitoringService', 'OrchestrationService', 'ProphetConfidenceCalculator', 'ProphetPredictor', 'XGBoostConfidenceCalculator', 'XGBoostPredictor']}

}
