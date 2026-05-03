# 📈 Stock Price Prediction Application

An AI-powered stock price prediction application that uses machine learning (TensorFlow.js with LSTM neural networks) to predict whether stock prices will go up or down based on historical data.

## 🚀 Features

- **Machine Learning Predictions**: Uses LSTM (Long Short-Term Memory) neural networks for time series prediction
- **Interactive UI**: Beautiful, responsive web interface with real-time charts
- **Data Visualization**: Chart.js integration for visualizing historical stock prices
- **Easy Data Input**: Support for CSV format data input or sample data
- **Confidence Metrics**: Provides prediction confidence and detailed metrics

## 🛠️ Technologies Used

- **Backend**: Node.js, Express.js (serves static files)
- **Machine Learning**: TensorFlow.js (browser-based LSTM neural networks)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Visualization**: Chart.js
- **Architecture**: Client-side ML processing (no build tools required!)

## 📋 Prerequisites

- Node.js (v14 or higher)
- npm or yarn package manager

## 🔧 Installation

1. **Install dependencies**:
```bash
npm install
```

2. **Start the server**:
```bash
npm start
```

3. **Open your browser** and navigate to:
```
http://localhost:3000
```

## 📖 How to Use

### Step 1: Input Stock Data
- Enter your stock symbol (e.g., AAPL, GOOGL)
- Provide historical stock data in CSV format: `date,close`
- Or click "Load Sample Data" to use pre-loaded example data

### Step 2: Parse & Visualize
- Click "Parse & Visualize" to process your data
- View the historical price chart

### Step 3: Train the Model
- Click "Train Model" to train the AI with your data
- Wait for training to complete (typically 30-60 seconds)
- View training metrics (loss and MAE)

### Step 4: Make Predictions
- Click "Predict Next Day" to get AI predictions
- View prediction results including:
  - Direction (UP ↑ or DOWN ↓)
  - Predicted price
  - Price change
  - Percent change
  - Confidence level

## 📊 Data Format

Input data should be in CSV format with two columns:
```
date,close
2024-01-01,150.25
2024-01-02,152.30
2024-01-03,151.80
```

- **date**: Date in YYYY-MM-DD format
- **close**: Closing price as a decimal number

## 🧠 How It Works

### Machine Learning Model

The application uses a deep learning model with the following architecture:

1. **LSTM Layer 1**: 50 units with return sequences
2. **Dropout Layer**: 20% dropout for regularization
3. **LSTM Layer 2**: 50 units
4. **Dropout Layer**: 20% dropout
5. **Dense Layer**: 25 units with ReLU activation
6. **Output Layer**: 1 unit for price prediction

### Training Process

1. **Data Normalization**: Scales data to [0, 1] range
2. **Sequence Creation**: Creates time series sequences (lookback window of 5 days)
3. **Model Training**: Trains for 50 epochs with validation split
4. **Optimization**: Uses Adam optimizer with MSE loss

### Prediction Process

1. Takes the last 5 days of data
2. Normalizes using training parameters
3. Feeds through trained model
4. Denormalizes output to get actual price
5. Calculates direction, change, and confidence

## 🎯 API Endpoints

### POST /api/train
Train the model with historical stock data.

**Request Body**:
```json
{
  "stockData": [
    { "date": "2024-01-01", "close": 150.25 },
    { "date": "2024-01-02", "close": 152.30 }
  ]
}
```

**Response**:
```json
{
  "success": true,
  "message": "Model trained successfully",
  "metrics": {
    "loss": 0.0023,
    "mae": 0.0156
  }
}
```

### POST /api/predict
Make a prediction for the next day.

**Request Body**:
```json
{
  "stockData": [
    { "date": "2024-01-01", "close": 150.25 },
    { "date": "2024-01-02", "close": 152.30 }
  ]
}
```

**Response**:
```json
{
  "success": true,
  "prediction": "UP",
  "confidence": "75.50",
  "predictedPrice": "153.45",
  "currentPrice": "152.30",
  "priceChange": "1.15",
  "percentChange": "0.76"
}
```

## ⚠️ Disclaimer

**This application is for educational purposes only and should not be used as financial advice.**

Stock market predictions are inherently uncertain, and this tool should not be the sole basis for investment decisions. Always:
- Do your own research
- Consult with financial advisors
- Consider multiple factors beyond price predictions
- Understand the risks involved in stock trading

## 🔮 Future Enhancements

- [ ] Real-time stock data integration (Alpha Vantage, Yahoo Finance API)
- [ ] Multiple stock comparison
- [ ] Advanced technical indicators (RSI, MACD, Bollinger Bands)
- [ ] Longer-term predictions (weekly, monthly)
- [ ] Model performance tracking
- [ ] User authentication and saved predictions
- [ ] Export predictions to CSV
- [ ] Mobile app version

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📝 License

MIT License - feel free to use this project for learning and development.

## 🙏 Acknowledgments

- TensorFlow.js team for the amazing ML library
- Chart.js for beautiful visualizations
- The open-source community

---

**Happy Predicting! 📊🚀**
