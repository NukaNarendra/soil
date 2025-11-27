document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();

    const submitBtn = document.getElementById('predictBtn');
    const originalBtnText = submitBtn.innerText;
    submitBtn.innerText = 'Analyzing...';
    submitBtn.disabled = true;

    const formData = {
        N: parseFloat(document.getElementById('n').value),
        P: parseFloat(document.getElementById('p').value),
        K: parseFloat(document.getElementById('k').value),
        temperature: parseFloat(document.getElementById('temperature').value),
        humidity: parseFloat(document.getElementById('humidity').value),
        ph: parseFloat(document.getElementById('ph').value),
        rainfall: parseFloat(document.getElementById('rainfall').value),
        soil_moisture: parseFloat(document.getElementById('soil_moisture').value)
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });

        if (!response.ok) {
            throw new Error('Prediction failed: ' + response.statusText);
        }

        const result = await response.json();
        displayResult(result);
    } catch (error) {
        console.error('Error:', error);
        alert('Error: ' + error.message);
    } finally {
        submitBtn.innerText = originalBtnText;
        submitBtn.disabled = false;
    }
});

function displayResult(data) {
    const resultContainer = document.getElementById('result');
    const predictedType = document.getElementById('predictedType');
    const predictedCrop = document.getElementById('predictedCrop');
    const confidenceScore = document.getElementById('confidenceScore');
    const probabilitiesDiv = document.getElementById('probabilities');

    predictedType.innerText = data.soil_type;
    predictedCrop.innerText = data.predicted_crop.charAt(0).toUpperCase() + data.predicted_crop.slice(1);
    confidenceScore.innerText = (data.confidence * 100).toFixed(1);

    // Show top 3 probabilities
    const sortedProbs = Object.entries(data.probabilities)
        .sort(([, a], [, b]) => b - a)
        .slice(0, 3);

    probabilitiesDiv.innerHTML = '<h3>Top Alternative Crops:</h3>';
    for (const [type, prob] of sortedProbs) {
        const probItem = document.createElement('div');
        probItem.className = 'prob-item';
        probItem.innerHTML = `<span>${type}</span><span>${(prob * 100).toFixed(1)}%</span>`;
        probabilitiesDiv.appendChild(probItem);
    }

    resultContainer.classList.remove('hidden');
    resultContainer.scrollIntoView({ behavior: 'smooth' });
}
