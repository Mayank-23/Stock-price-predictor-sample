let stockDataArray = [];
let chart = null;

// Load sample data
function loadSampleData() {
    const sampleData = `2024-01-01,150.25
2024-01-02,152.30
2024-01-03,151.80
2024-01-04,153.50
2024-01-05,154.20
2024-01-08,155.10
2024-01-09,154.80
2024-01-10,156.30
2024-01-11,157.50
2024-01-12,156.90
2024-01-15,158.20
2024-01-16,159.40
2024-01-17,158.80
2024-01-18,160.50
2024-01-19,161.20
2024-01-22,162.10
2024-01-23,161.50
2024-01-24,163.30
2024-01-25,164.80
2024-01-26,165.20
2024-01-29,166.50
2024-01-30,165.90
2024-01-31,167.20
2024-02-01,168.50
2024-02-02,169.30
2024-02-05,170.10
2024-02-06,169.50
2024-02-07,171.20
2024-02-08,172.40
2024-02-09,171.80
2024-02-12,173.50
2024-02-13,174.20
2024-02-14,175.80
2024-02-15,176.50
2024-02-16,177.30`;
    
    document.getElementById('stockData').value = sampleData;
    showStatus('trainingStatus', 'Sample data loaded successfully!', 'success');
}

// Parse and visualize data
function parseAndVisualize() {
    const dataText = document.getElementById('stockData').value.trim();
    
    if (!dataText) {
        showStatus('trainingStatus', 'Please enter stock data first.', 'error');
        return;
    }
    
    try {
        const lines = dataText.split('\n');
        stockDataArray = lines.map(line => {
            const [date, close] = line.split(',');
            return {
                date: date.trim(),
                close: parseFloat(close.trim())
            };
        }).filter(item => item.date && !isNaN(item.close));
        
        if (stockDataArray.length < 10) {
            showStatus('trainingStatus', 'Please provide at least 10 data points.', 'error');
            return;
        }
        
        visualizeData();
        showStatus('trainingStatus', `Successfully parsed ${stockDataArray.length} data points.`, 'success');
        document.getElementById('trainBtn').disabled = false;
    } catch (error) {
        showStatus('trainingStatus', 'Error parsing data: ' + error.message, 'error');
    }
}

// Visualize data with Chart.js
function visualizeData() {
    const ctx = document.getElementById('priceChart').getContext('2d');
    
    if (chart) {
        chart.destroy();
    }
    
    chart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: stockDataArray.map(d => d.date),
            datasets: [{
                label: 'Closing Price',
                data: stockDataArray.map(d => d.close),
                borderColor: '#667eea',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                borderWidth: 2,
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            },
            scales: {
                y: {
                    beginAtZero: false,
                    ticks: {
                        callback: function(value) {
                            return '₹' + value.toFixed(2);
                        }
                    }
                }
            }
        }
    });
}

// Train the model
async function trainModel() {
    if (stockDataArray.length < 10) {
        showStatus('trainingStatus', 'Please parse data first.', 'error');
        return;
    }
    
    const trainBtn = document.getElementById('trainBtn');
    trainBtn.disabled = true;
    trainBtn.classList.add('loading');
    trainBtn.textContent = 'Training...';
    
    showStatus('trainingStatus', 'Training model... This may take a minute.', 'info');
    
    try {
        const result = await trainMLModel(stockDataArray, (epoch, totalEpochs, logs) => {
            if (epoch % 10 === 0) {
                showStatus('trainingStatus', 
                    `Training... Epoch ${epoch}/${totalEpochs} - Loss: ${logs.loss.toFixed(4)}`, 
                    'info');
            }
        });
        
        if (result.success) {
            const valLossText = result.metrics.valLoss ? `, Val Loss: ${result.metrics.valLoss.toFixed(4)}` : '';
            showStatus('trainingStatus', 
                `✅ Model trained successfully! Loss: ${result.metrics.loss.toFixed(4)}, MAE: ${result.metrics.mae.toFixed(4)}${valLossText}`, 
                'success');
            document.getElementById('predictBtn').disabled = false;
        } else {
            showStatus('trainingStatus', 'Training failed: ' + result.error, 'error');
        }
    } catch (error) {
        showStatus('trainingStatus', 'Error: ' + error.message, 'error');
    } finally {
        trainBtn.disabled = false;
        trainBtn.classList.remove('loading');
        trainBtn.textContent = 'Train Model';
    }
}

// Make prediction
async function makePrediction() {
    if (stockDataArray.length < 5) {
        showStatus('trainingStatus', 'Need at least 5 data points for prediction.', 'error');
        return;
    }
    
    const predictBtn = document.getElementById('predictBtn');
    predictBtn.disabled = true;
    predictBtn.classList.add('loading');
    predictBtn.textContent = 'Predicting...';
    
    try {
        const result = await predictNextDay(stockDataArray);
        displayPrediction(result);
    } catch (error) {
        showStatus('trainingStatus', 'Error: ' + error.message, 'error');
    } finally {
        predictBtn.disabled = false;
        predictBtn.classList.remove('loading');
        predictBtn.textContent = 'Predict Next Day';
    }
}

// Display prediction results
function displayPrediction(result) {
    const resultDiv = document.getElementById('predictionResult');
    const directionClass = result.direction === 'UP' ? 'up' : 'down';
    const arrow = result.direction === 'UP' ? '↑' : '↓';
    
    let technicalHtml = '';
    if (result.technicalIndicators) {
        technicalHtml = `
            <div class="technical-indicators">
                <h4>Technical Indicators</h4>
                <div class="indicator-grid">
                    <div class="indicator-item">
                        <span class="indicator-label">RSI:</span>
                        <span class="indicator-value">${result.technicalIndicators.rsi}</span>
                    </div>
                    <div class="indicator-item">
                        <span class="indicator-label">SMA(5):</span>
                        <span class="indicator-value">₹${result.technicalIndicators.sma5}</span>
                    </div>
                    <div class="indicator-item">
                        <span class="indicator-label">SMA(10):</span>
                        <span class="indicator-value">₹${result.technicalIndicators.sma10}</span>
                    </div>
                    <div class="indicator-item">
                        <span class="indicator-label">Momentum:</span>
                        <span class="indicator-value">${result.technicalIndicators.momentum}</span>
                    </div>
                    <div class="indicator-item">
                        <span class="indicator-label">Volatility:</span>
                        <span class="indicator-value">${result.technicalIndicators.volatility}</span>
                    </div>
                </div>
            </div>
        `;
    }
    
    resultDiv.innerHTML = `
        <div class="prediction-card">
            <h3>Prediction Result</h3>
            <div class="prediction-direction ${directionClass}">
                ${arrow} ${result.direction}
            </div>
            <div class="prediction-details">
                <div class="detail-item">
                    <div class="detail-label">Current Price</div>
                    <div class="detail-value">₹${result.currentPrice}</div>
                </div>
                <div class="detail-item">
                    <div class="detail-label">Predicted Price</div>
                    <div class="detail-value">₹${result.predictedPrice}</div>
                </div>
                <div class="detail-item">
                    <div class="detail-label">Price Change</div>
                    <div class="detail-value ${directionClass}">₹${result.priceChange}</div>
                </div>
                <div class="detail-item">
                    <div class="detail-label">Percent Change</div>
                    <div class="detail-value ${directionClass}">${result.percentChange}%</div>
                </div>
                <div class="detail-item">
                    <div class="detail-label">Confidence</div>
                    <div class="detail-value">${result.confidence}%</div>
                </div>
            </div>
            ${technicalHtml}
        </div>
    `;
}

// Show status message
function showStatus(elementId, message, type) {
    const statusDiv = document.getElementById(elementId);
    statusDiv.textContent = message;
    statusDiv.className = `status-message show ${type}`;
    
    setTimeout(() => {
        statusDiv.classList.remove('show');
    }, 5000);
}
