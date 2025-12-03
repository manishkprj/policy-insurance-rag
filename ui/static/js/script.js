document.addEventListener('DOMContentLoaded', function() {
    const chatContainer = document.getElementById('chatContainer');
    const sendBtn = document.getElementById('sendBtn');
    const userInput = document.getElementById('userInput');
    const uploadForm = document.getElementById('uploadForm');
    const uploadStatus = document.getElementById('uploadStatus');

    const uploadIconBtn = document.getElementById('uploadIconBtn');
    const fileInput = document.getElementById('fileInput');

    uploadIconBtn.addEventListener('click', function() {
        fileInput.click();
    });

    fileInput.addEventListener('change', async function() {
        if (fileInput.files.length > 0) {
            const formData = new FormData(uploadForm);

            try {
                document.getElementById('uploadSpinner').style.display = 'block'; // Show spinner

                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                uploadStatus.textContent = ''; // Clear any old text silently
                fileInput.value = ''; // Clear selected files after upload

                if (response.ok && data.message) {
                    showToast(data.message, true); // Show success toast with API message
                } else {
                    showToast('Error uploading files.', false); // Show error toast
                }
            } catch (error) {
                console.log(error)
                uploadStatus.textContent = ''; // Clear text silently
                showToast('Error uploading files.', false);
            } finally {
                document.getElementById('uploadSpinner').style.display = 'none'; // Hide spinner
            }
        }
    });

    // Handle Send Button
    sendBtn.addEventListener('click', sendMessage);

    // Handle Enter Key
    userInput.addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            e.preventDefault();
            sendMessage(e);
        }
    });

    async function sendMessage(e) {
        e.preventDefault(); // Prevent page reload on button click

        const message = userInput.value.trim();
        if (!message) return;

        appendMessage('user', message);
        userInput.value = '';

        // Add typing indicator
        const typingIndicator = createTypingIndicator();
        chatContainer.appendChild(typingIndicator);
        scrollToBottom();

        try {
            const response = await fetch('/query', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ message })
            });
            const data = await response.json();

            // Remove typing indicator
            typingIndicator.remove();

            appendMessage('system', data.response || 'No response from server.');

            const showSourcesCheckbox = document.getElementById('showSourcesCheckbox');

            // Display retrieved nodes (sources) only if checkbox is checked
            if (showSourcesCheckbox && showSourcesCheckbox.checked && data.retrieved_nodes && data.retrieved_nodes.length > 0) {
                const sourcesHeader = document.createElement('div');
                sourcesHeader.classList.add('message', 'system');
                sourcesHeader.innerHTML = '<strong>Sources:</strong>';
                chatContainer.appendChild(sourcesHeader);

                data.retrieved_nodes.forEach((node, index) => {
                    const nodeDiv = document.createElement('div');
                    nodeDiv.classList.add('message', 'system', 'source-node');
                    nodeDiv.innerHTML = `<strong>Node ${index + 1}</strong><br>
                                         <em>Similarity Score:</em> ${node.score}<br>
                                         <em>Text:</em> ${node.text}`;
                    chatContainer.appendChild(nodeDiv);
                });
            }

            scrollToBottom();
        } catch (error) {
            typingIndicator.remove();
            appendMessage('system', 'Error communicating with server.');
        }
    }

    function appendMessage(sender, text) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', sender);

        const messageText = document.createElement('div');
        // Replace newline characters with <br> for proper line breaks in HTML
        messageText.innerHTML = text.replace(/\n/g, '<br>');

        const timestamp = document.createElement('small');
        const now = new Date();
        const hours = now.getHours() % 12 || 12;
        const minutes = now.getMinutes().toString().padStart(2, '0');
        const ampm = now.getHours() >= 12 ? 'PM' : 'AM';
        timestamp.textContent = `${hours}:${minutes} ${ampm}`;

        messageDiv.appendChild(messageText);
        messageDiv.appendChild(timestamp);

        chatContainer.appendChild(messageDiv);
    }

    function createTypingIndicator() {
        const typingDiv = document.createElement('div');
        typingDiv.classList.add('message', 'system', 'typing-indicator');
        typingDiv.innerHTML = '<span></span><span></span><span></span>';
        return typingDiv;
    }

    function scrollToBottom() {
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function showToast(message, isSuccess = true) {
        const toastContainer = document.getElementById('toastContainer') || createToastContainer();
        
        const toast = document.createElement('div');
        toast.className = `toast align-items-center text-white ${isSuccess ? 'bg-success' : 'bg-danger'} border-0`;
        toast.setAttribute('role', 'alert');
        toast.setAttribute('aria-live', 'assertive');
        toast.setAttribute('aria-atomic', 'true');
        toast.style.minWidth = '250px';
        toast.style.marginTop = '10px';

        toast.innerHTML = `
            <div class="d-flex">
                <div class="toast-body">
                    ${message}
                </div>
                <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
            </div>
        `;

        toastContainer.appendChild(toast);

        const bootstrapToast = new bootstrap.Toast(toast, { delay: 3000 });
        bootstrapToast.show();
    }

    function createToastContainer() {
        const container = document.createElement('div');
        container.id = 'toastContainer';
        container.className = 'toast-container position-fixed bottom-0 end-0 p-3';
        document.body.appendChild(container);
        return container;
    }

    const updateConfigBtn = document.getElementById('updateConfigBtn');
    updateConfigBtn.addEventListener('click', async function() {
        const configData = {
            showSources: document.getElementById('showSourcesCheckbox').checked,
            embeddingModel: document.getElementById('embeddingModel').value,
            sentenceSplitter: document.getElementById('sentenceSplitter').value,
            contextWindow: parseInt(document.getElementById('contextWindow').value),
            numOutput: parseInt(document.getElementById('numOutput').value),
            chunkOverlap: parseInt(document.getElementById('chunkOverlap').value),
            chunkSize: parseInt(document.getElementById('chunkSize').value)
        };

        try {
            const response = await fetch('/update_config', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(configData)
            });
            const data = await response.json();

            if (response.ok && data.message) {
                // Close the configuration canvas
                const configSidebar = bootstrap.Offcanvas.getInstance(document.getElementById('configSidebar'));
                if (configSidebar) {
                    configSidebar.hide();
                }
                showToast(data.message, true);
            } else {
                showToast('Error updating configuration.', false);
            }
        } catch (error) {
            console.error(error);
            showToast('Error updating configuration.', false);
        }
    });

    async function loadConfigAndPrefill() {
        try {
            const response = await fetch('/get_config');
            if (response.ok) {
                const config = await response.json();

                document.getElementById('showSourcesCheckbox').checked = config.showSources ?? true;
                document.getElementById('embeddingModel').value = config.embeddingModel ?? 'OpenAIEmbedding';
                document.getElementById('sentenceSplitter').value = config.sentenceSplitter ?? 'SentenceSplitter';
                document.getElementById('contextWindow').value = config.contextWindow ?? 3900;
                document.getElementById('numOutput').value = config.numOutput ?? 512;
                document.getElementById('chunkOverlap').value = config.chunkOverlap ?? 100;
                document.getElementById('chunkSize').value = config.chunkSize ?? 512;

                console.log('✅ Configuration prefilled successfully.');
            }
        } catch (error) {
            console.error('⚠️ Failed to load saved configuration.', error);
        }
    }

    // Call loadConfigAndPrefill on startup
    loadConfigAndPrefill();
});
