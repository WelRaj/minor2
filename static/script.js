function checkSpam() {
    let message = document.getElementById("message").value;

    fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: message })
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("output").classList.remove("hidden");

        document.getElementById("result").innerText = data.result;
        document.getElementById("type").innerText = data.type;
        document.getElementById("description").innerText = data.description;
    });
}