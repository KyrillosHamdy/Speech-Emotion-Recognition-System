const API_URL = 'http://localhost:8000/analyze';
const fileInput = document.getElementById('file-input');
const dropZone = document.getElementById('drop-zone');
const loader = document.getElementById('loader');
const resultsArea = document.getElementById('results-area');
const audioPlayer = document.getElementById('audio-player');

let timelineChart = null;
let distributionChart = null;

const emotionConfig = {
    angry: { color: '#ef4444', emoji: '😠', summary: 'The customer sounds frustrated or angry. Immediate attention suggested.' },
    disgust: { color: '#f59e0b', emoji: '😒', summary: 'There is a hint of dissatisfaction or disgust in the speech.' },
    fearful: { color: '#a855f7', emoji: '😨', summary: 'The customer sounds anxious or fearful. Empathy is key.' },
    happy: { color: '#22c55e', emoji: '😊', summary: 'The customer is happy and satisfied with the service.' },
    neutral: { color: '#64748b', emoji: '😶', summary: 'The conversation is calm and neutral.' },
    sad: { color: '#3b82f6', emoji: '😢', summary: 'The customer sounds disappointed or sad.' }
};

// Handle Drag & Drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFileUpload(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFileUpload(e.target.files[0]);
    }
});

async function handleFileUpload(file) {
    // UI Updates
    loader.style.display = 'block';
    resultsArea.style.display = 'none';
    
    // Set audio player source
    const url = URL.createObjectURL(file);
    audioPlayer.src = url;

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error('Analysis failed');

        const data = await response.json();
        displayResults(data);
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        loader.style.display = 'none';
    }
}

function displayResults(data) {
    resultsArea.style.display = 'grid';
    
    // Update Dominant Emotion
    const emo = data.dominant_emotion;
    document.getElementById('dominant-icon').innerText = emotionConfig[emo].emoji;
    document.getElementById('dominant-text').innerText = emo.charAt(0).toUpperCase() + emo.slice(1);
    document.getElementById('analysis-summary').innerText = emotionConfig[emo].summary;

    updateCharts(data);
}

function updateCharts(data) {
    // 1. Timeline Chart
    const timelineCtx = document.getElementById('timelineChart').getContext('2d');
    const labels = data.timeline.map(t => t.timestamp !== undefined ? t.timestamp + 's' : '0s');
    const confidenceData = data.timeline.map(t => t.confidence * 100);
    const emotions = data.timeline.map(t => t.emotion);

    if (timelineChart) timelineChart.destroy();
    timelineChart = new Chart(timelineCtx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Sentiment Confidence (%)',
                data: confidenceData,
                borderColor: '#6366f1',
                backgroundColor: 'rgba(99, 102, 241, 0.2)',
                fill: true,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            plugins: {
                tooltip: {
                    callbacks: {
                        afterLabel: function(context) {
                            return 'Detected: ' + emotions[context.dataIndex];
                        }
                    }
                }
            },
            scales: {
                y: { beginAtZero: true, max: 100, grid: { color: 'rgba(255,255,255,0.05)' } },
                x: { grid: { display: false } }
            }
        }
    });

    // 2. Distribution Chart
    const distCtx = document.getElementById('distributionChart').getContext('2d');
    const distLabels = Object.keys(data.distribution);
    const distValues = Object.values(data.distribution);
    const colors = distLabels.map(l => emotionConfig[l].color);

    if (distributionChart) distributionChart.destroy();
    distributionChart = new Chart(distCtx, {
        type: 'doughnut',
        data: {
            labels: distLabels,
            datasets: [{
                data: distValues,
                backgroundColor: colors,
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { position: 'bottom', labels: { color: '#f8fafc' } }
            }
        }
    });
}

// Track audio playback to show real-time emotion
audioPlayer.addEventListener('timeupdate', () => {
    // Logic to find current segment and highlight in UI
    const currentTime = audioPlayer.currentTime;
    document.getElementById('current-timestamp').innerText = Math.floor(currentTime) + 's';
    
    // In a real app, we'd search the timeline data for the closest segment
});
