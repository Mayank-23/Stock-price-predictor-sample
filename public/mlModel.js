// Enhanced Machine Learning Model using TensorFlow.js in the browser

let model = null;
let normParams = null;

/**
 * Calculate technical indicators for better predictions
 */
function calculateTechnicalIndicators(data) {
  const prices = data.map(d => d.close);
  const indicators = [];
  
  for (let i = 0; i < prices.length; i++) {
    const indicator = {
      price: prices[i],
      sma5: 0,
      sma10: 0,
      rsi: 50,
      momentum: 0,
      volatility: 0
    };
    
    // Simple Moving Average (5 days)
    if (i >= 4) {
      indicator.sma5 = prices.slice(i - 4, i + 1).reduce((a, b) => a + b, 0) / 5;
    } else {
      indicator.sma5 = prices[i];
    }
    
    // Simple Moving Average (10 days)
    if (i >= 9) {
      indicator.sma10 = prices.slice(i - 9, i + 1).reduce((a, b) => a + b, 0) / 10;
    } else {
      indicator.sma10 = prices[i];
    }
    
    // Momentum (rate of change)
    if (i >= 1) {
      indicator.momentum = (prices[i] - prices[i - 1]) / prices[i - 1];
    }
    
    // RSI (Relative Strength Index) - simplified
    if (i >= 14) {
      let gains = 0;
      let losses = 0;
      for (let j = i - 13; j <= i; j++) {
        const change = prices[j] - prices[j - 1];
        if (change > 0) gains += change;
        else losses += Math.abs(change);
      }
      const avgGain = gains / 14;
      const avgLoss = losses / 14;
      const rs = avgLoss === 0 ? 100 : avgGain / avgLoss;
      indicator.rsi = 100 - (100 / (1 + rs));
    }
    
    // Volatility (standard deviation of last 5 days)
    if (i >= 4) {
      const recent = prices.slice(i - 4, i + 1);
      const mean = recent.reduce((a, b) => a + b, 0) / 5;
      const variance = recent.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / 5;
      indicator.volatility = Math.sqrt(variance) / mean;
    }
    
    indicators.push(indicator);
  }
  
  return indicators;
}

/**
 * Normalize data to range [0, 1] with multiple features
 */
function normalizeData(data) {
  const indicators = calculateTechnicalIndicators(data);
  
  // Extract all features
  const prices = indicators.map(d => d.price);
  const sma5 = indicators.map(d => d.sma5);
  const sma10 = indicators.map(d => d.sma10);
  const rsi = indicators.map(d => d.rsi);
  const momentum = indicators.map(d => d.momentum);
  const volatility = indicators.map(d => d.volatility);
  
  // Calculate min/max for each feature
  const priceMin = Math.min(...prices);
  const priceMax = Math.max(...prices);
  const sma5Min = Math.min(...sma5);
  const sma5Max = Math.max(...sma5);
  const sma10Min = Math.min(...sma10);
  const sma10Max = Math.max(...sma10);
  const rsiMin = Math.min(...rsi);
  const rsiMax = Math.max(...rsi);
  const momentumMin = Math.min(...momentum);
  const momentumMax = Math.max(...momentum);
  const volatilityMin = Math.min(...volatility);
  const volatilityMax = Math.max(...volatility);
  
  // Normalize all features
  const normalized = indicators.map(ind => [
    (ind.price - priceMin) / (priceMax - priceMin || 1),
    (ind.sma5 - sma5Min) / (sma5Max - sma5Min || 1),
    (ind.sma10 - sma10Min) / (sma10Max - sma10Min || 1),
    (ind.rsi - rsiMin) / (rsiMax - rsiMin || 1),
    (ind.momentum - momentumMin) / (momentumMax - momentumMin || 1),
    (ind.volatility - volatilityMin) / (volatilityMax - volatilityMin || 1)
  ]);
  
  return {
    normalized,
    params: {
      priceMin, priceMax,
      sma5Min, sma5Max,
      sma10Min, sma10Max,
      rsiMin, rsiMax,
      momentumMin, momentumMax,
      volatilityMin, volatilityMax
    }
  };
}

/**
 * Denormalize data back to original scale
 */
function denormalize(value, min, max) {
  return value * (max - min) + min;
}

/**
 * Create sequences for time series prediction with multiple features
 */
function createSequences(data, lookback = 10) {
  const sequences = [];
  const labels = [];
  
  for (let i = 0; i < data.length - lookback; i++) {
    sequences.push(data.slice(i, i + lookback));
    labels.push(data[i + lookback][0]); // Predict only the price (first feature)
  }
  
  return { sequences, labels };
}

/**
 * Build and compile the enhanced neural network model
 */
function buildModel(lookback, numFeatures) {
  const newModel = tf.sequential();
  
  // First LSTM layer with more units
  newModel.add(tf.layers.lstm({
    units: 128,
    returnSequences: true,
    inputShape: [lookback, numFeatures]
  }));
  
  newModel.add(tf.layers.dropout({ rate: 0.3 }));
  
  // Second LSTM layer
  newModel.add(tf.layers.lstm({
    units: 64,
    returnSequences: true
  }));
  
  newModel.add(tf.layers.dropout({ rate: 0.3 }));
  
  // Third LSTM layer
  newModel.add(tf.layers.lstm({
    units: 32,
    returnSequences: false
  }));
  
  newModel.add(tf.layers.dropout({ rate: 0.2 }));
  
  // Dense layers
  newModel.add(tf.layers.dense({ units: 16, activation: 'relu' }));
  newModel.add(tf.layers.dense({ units: 1 }));
  
  newModel.compile({
    optimizer: tf.train.adam(0.0005),
    loss: 'meanSquaredError',
    metrics: ['mae', 'mse']
  });
  
  return newModel;
}

/**
 * Train the enhanced model with stock data
 */
async function trainMLModel(stockData, onProgress) {
  try {
    const lookback = 10; // Increased lookback window
    
    // Normalize the data with technical indicators
    const { normalized, params } = normalizeData(stockData);
    normParams = params;
    
    // Create sequences
    const { sequences, labels } = createSequences(normalized, lookback);
    
    if (sequences.length === 0) {
      throw new Error('Not enough data to create training sequences');
    }
    
    if (sequences.length < 20) {
      throw new Error('Need at least 30 data points for reliable training');
    }
    
    // Convert to tensors
    const xs = tf.tensor3d(sequences);
    const ys = tf.tensor2d(labels.map(val => [val]));
    
    // Build model
    if (model) {
      model.dispose();
    }
    const numFeatures = normalized[0].length;
    model = buildModel(lookback, numFeatures);
    
    // Train model with more epochs
    const history = await model.fit(xs, ys, {
      epochs: 100,
      batchSize: 16,
      validationSplit: 0.2,
      shuffle: true,
      verbose: 0,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          if (onProgress) {
            onProgress(epoch + 1, 100, logs);
          }
        }
      }
    });
    
    // Clean up tensors
    xs.dispose();
    ys.dispose();
    
    const finalLoss = history.history.loss[history.history.loss.length - 1];
    const finalMae = history.history.mae[history.history.mae.length - 1];
    const valLoss = history.history.val_loss ? history.history.val_loss[history.history.val_loss.length - 1] : finalLoss;
    
    return {
      success: true,
      metrics: {
        loss: finalLoss,
        mae: finalMae,
        valLoss: valLoss
      }
    };
  } catch (error) {
    console.error('Training error:', error);
    throw error;
  }
}

/**
 * Predict the next day's stock movement with enhanced confidence calculation
 */
async function predictNextDay(stockData) {
  try {
    if (!model) {
      throw new Error('Model not trained. Please train the model first.');
    }
    
    if (!normParams) {
      throw new Error('Normalization parameters not found. Please train the model first.');
    }
    
    const lookback = 10;
    const recentData = stockData.slice(-lookback);
    
    if (recentData.length < lookback) {
      throw new Error(`Need at least ${lookback} data points for prediction`);
    }
    
    // Calculate technical indicators for recent data
    const indicators = calculateTechnicalIndicators(recentData);
    
    // Normalize recent data using stored parameters
    const normalizedRecent = indicators.map(ind => [
      (ind.price - normParams.priceMin) / (normParams.priceMax - normParams.priceMin || 1),
      (ind.sma5 - normParams.sma5Min) / (normParams.sma5Max - normParams.sma5Min || 1),
      (ind.sma10 - normParams.sma10Min) / (normParams.sma10Max - normParams.sma10Min || 1),
      (ind.rsi - normParams.rsiMin) / (normParams.rsiMax - normParams.rsiMin || 1),
      (ind.momentum - normParams.momentumMin) / (normParams.momentumMax - normParams.momentumMin || 1),
      (ind.volatility - normParams.volatilityMin) / (normParams.volatilityMax - normParams.volatilityMin || 1)
    ]);
    
    // Create input tensor
    const inputTensor = tf.tensor3d([normalizedRecent]);
    
    // Make multiple predictions for confidence estimation
    const numPredictions = 5;
    const predictions = [];
    
    for (let i = 0; i < numPredictions; i++) {
      const prediction = model.predict(inputTensor);
      const predictedNormalized = (await prediction.data())[0];
      const predictedPrice = denormalize(predictedNormalized, normParams.priceMin, normParams.priceMax);
      predictions.push(predictedPrice);
      prediction.dispose();
    }
    
    // Calculate average prediction and standard deviation
    const avgPrediction = predictions.reduce((a, b) => a + b, 0) / predictions.length;
    const variance = predictions.reduce((sum, val) => sum + Math.pow(val - avgPrediction, 2), 0) / predictions.length;
    const stdDev = Math.sqrt(variance);
    
    const lastPrice = recentData[recentData.length - 1].close;
    const lastIndicator = indicators[indicators.length - 1];
    
    // Determine direction
    const direction = avgPrediction > lastPrice ? 'UP' : 'DOWN';
    const priceChange = avgPrediction - lastPrice;
    const percentChange = (priceChange / lastPrice) * 100;
    
    // Enhanced confidence calculation
    let confidence = 50;
    
    // Factor 1: Prediction consistency (lower std dev = higher confidence)
    const consistencyScore = Math.max(0, 100 - (stdDev / lastPrice * 1000));
    confidence += consistencyScore * 0.2;
    
    // Factor 2: Technical indicators alignment
    let technicalScore = 0;
    
    // RSI indicator
    if (direction === 'UP' && lastIndicator.rsi < 70) technicalScore += 10;
    if (direction === 'DOWN' && lastIndicator.rsi > 30) technicalScore += 10;
    
    // Moving average crossover
    if (direction === 'UP' && lastIndicator.sma5 > lastIndicator.sma10) technicalScore += 10;
    if (direction === 'DOWN' && lastIndicator.sma5 < lastIndicator.sma10) technicalScore += 10;
    
    // Momentum alignment
    if ((direction === 'UP' && lastIndicator.momentum > 0) || 
        (direction === 'DOWN' && lastIndicator.momentum < 0)) {
      technicalScore += 10;
    }
    
    confidence += technicalScore * 0.3;
    
    // Factor 3: Magnitude of change (moderate changes are more reliable)
    const magnitudeScore = Math.abs(percentChange) > 0.5 && Math.abs(percentChange) < 5 ? 10 : 0;
    confidence += magnitudeScore;
    
    // Cap confidence between 40 and 95
    confidence = Math.max(40, Math.min(95, confidence));
    
    // Clean up tensors
    inputTensor.dispose();
    
    return {
      direction,
      predictedPrice: avgPrediction.toFixed(2),
      currentPrice: lastPrice.toFixed(2),
      priceChange: priceChange.toFixed(2),
      percentChange: percentChange.toFixed(2),
      confidence: confidence.toFixed(1),
      technicalIndicators: {
        rsi: lastIndicator.rsi.toFixed(2),
        sma5: lastIndicator.sma5.toFixed(2),
        sma10: lastIndicator.sma10.toFixed(2),
        momentum: (lastIndicator.momentum * 100).toFixed(2) + '%',
        volatility: (lastIndicator.volatility * 100).toFixed(2) + '%'
      }
    };
  } catch (error) {
    console.error('Prediction error:', error);
    throw error;
  }
}
