// Machine Learning Model using TensorFlow.js in the browser

let model = null;
let normParams = null;

/**
 * Normalize data to range [0, 1]
 */
function normalizeData(data) {
  const values = data.map(d => d.close);
  const min = Math.min(...values);
  const max = Math.max(...values);
  
  return {
    normalized: values.map(v => (v - min) / (max - min)),
    min,
    max
  };
}

/**
 * Denormalize data back to original scale
 */
function denormalize(value, min, max) {
  return value * (max - min) + min;
}

/**
 * Create sequences for time series prediction
 */
function createSequences(data, lookback = 5) {
  const sequences = [];
  const labels = [];
  
  for (let i = 0; i < data.length - lookback; i++) {
    sequences.push(data.slice(i, i + lookback));
    labels.push(data[i + lookback]);
  }
  
  return { sequences, labels };
}

/**
 * Build and compile the neural network model
 */
function buildModel(inputShape) {
  const newModel = tf.sequential();
  
  // LSTM layer for time series
  newModel.add(tf.layers.lstm({
    units: 50,
    returnSequences: true,
    inputShape: [inputShape, 1]
  }));
  
  newModel.add(tf.layers.dropout({ rate: 0.2 }));
  
  newModel.add(tf.layers.lstm({
    units: 50,
    returnSequences: false
  }));
  
  newModel.add(tf.layers.dropout({ rate: 0.2 }));
  
  newModel.add(tf.layers.dense({ units: 25, activation: 'relu' }));
  newModel.add(tf.layers.dense({ units: 1 }));
  
  newModel.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'meanSquaredError',
    metrics: ['mae']
  });
  
  return newModel;
}

/**
 * Train the model with stock data
 */
async function trainMLModel(stockData, onProgress) {
  try {
    const lookback = 5;
    
    // Normalize the data
    const { normalized, min, max } = normalizeData(stockData);
    normParams = { min, max };
    
    // Create sequences
    const { sequences, labels } = createSequences(normalized, lookback);
    
    if (sequences.length === 0) {
      throw new Error('Not enough data to create training sequences');
    }
    
    // Convert to tensors
    const xs = tf.tensor3d(sequences.map(seq => seq.map(val => [val])));
    const ys = tf.tensor2d(labels.map(val => [val]));
    
    // Build model
    if (model) {
      model.dispose();
    }
    model = buildModel(lookback);
    
    // Train model
    const history = await model.fit(xs, ys, {
      epochs: 50,
      batchSize: 32,
      validationSplit: 0.2,
      verbose: 0,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          if (onProgress) {
            onProgress(epoch + 1, 50, logs);
          }
        }
      }
    });
    
    // Clean up tensors
    xs.dispose();
    ys.dispose();
    
    const finalLoss = history.history.loss[history.history.loss.length - 1];
    const finalMae = history.history.mae[history.history.mae.length - 1];
    
    return {
      success: true,
      metrics: {
        loss: finalLoss,
        mae: finalMae
      }
    };
  } catch (error) {
    console.error('Training error:', error);
    throw error;
  }
}

/**
 * Predict the next day's stock movement
 */
async function predictNextDay(stockData) {
  try {
    if (!model) {
      throw new Error('Model not trained. Please train the model first.');
    }
    
    if (!normParams) {
      throw new Error('Normalization parameters not found. Please train the model first.');
    }
    
    const lookback = 5;
    const recentData = stockData.slice(-lookback);
    
    if (recentData.length < lookback) {
      throw new Error(`Need at least ${lookback} data points for prediction`);
    }
    
    // Use stored normalization parameters
    const { min, max } = normParams;
    const normalizedRecent = recentData.map(d => 
      (d.close - min) / (max - min)
    );
    
    // Create input tensor
    const inputTensor = tf.tensor3d([normalizedRecent.map(val => [val])]);
    
    // Make prediction
    const prediction = model.predict(inputTensor);
    const predictedNormalized = (await prediction.data())[0];
    
    // Denormalize prediction
    const predictedPrice = denormalize(predictedNormalized, min, max);
    const lastPrice = recentData[recentData.length - 1].close;
    
    // Determine direction
    const direction = predictedPrice > lastPrice ? 'UP' : 'DOWN';
    const priceChange = predictedPrice - lastPrice;
    const percentChange = (priceChange / lastPrice) * 100;
    
    // Calculate confidence based on magnitude of change
    const confidence = Math.min(Math.abs(percentChange) * 10 + 50, 95);
    
    // Clean up tensors
    inputTensor.dispose();
    prediction.dispose();
    
    return {
      direction,
      predictedPrice: predictedPrice.toFixed(2),
      currentPrice: lastPrice.toFixed(2),
      priceChange: priceChange.toFixed(2),
      percentChange: percentChange.toFixed(2),
      confidence: confidence.toFixed(2)
    };
  } catch (error) {
    console.error('Prediction error:', error);
    throw error;
  }
}
