const form = document.getElementById('predictionForm');
const input = document.getElementById('features');
const result = document.getElementById('result');
const nFeatures = Number(form.dataset.nFeatures);

function showResult(text, kind) {
    result.textContent = text;
    result.className = 'result ' + (kind || '');
}

form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const parts = input.value.split(',').map((s) => s.trim()).filter((s) => s !== '');
    const values = parts.map(Number);

    if (values.length !== nFeatures || values.some((v) => !Number.isFinite(v))) {
        showResult(`Please enter exactly ${nFeatures} numbers (you entered ${values.length}).`, 'error');
        return;
    }

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ data: values }),
        });
        const data = await response.json();
        if (!response.ok || data.error) {
            showResult('Error: ' + (data.error || response.statusText), 'error');
            return;
        }
        const pct = (data.fraud_probability * 100).toFixed(2);
        if (data.prediction === 1) {
            showResult(`Fraudulent transaction (fraud probability ${pct}%)`, 'fraud');
        } else {
            showResult(`Legitimate transaction (fraud probability ${pct}%)`, 'legit');
        }
    } catch (error) {
        console.error(error);
        showResult('An error occurred. Please try again.', 'error');
    }
});

document.querySelectorAll('[data-sample]').forEach((btn) => {
    btn.addEventListener('click', async () => {
        const samples = await (await fetch('/samples')).json();
        input.value = samples[btn.dataset.sample].join(', ');
        showResult('');
    });
});

document.getElementById('image-clique').addEventListener('click', () => {
    form.parentElement.classList.toggle('hidden');
});
