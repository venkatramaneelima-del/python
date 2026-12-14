const API_URL = "http://127.0.0.1:8000";

const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const stopBtn = document.getElementById("stopBtn");
const newChatBtn = document.getElementById("newChatBtn");
const messages = document.getElementById("messages");
const sessionList = document.getElementById("sessionList");
const statusDiv = document.getElementById("status");
const apiKeyInput = document.getElementById("apiKeyInput");
const saveKeyBtn = document.getElementById("saveKeyBtn");

let sessions = JSON.parse(
    localStorage.getItem("chatSessions") || "[]"
);

let currentSession = null;
let controller = null;

// Save sessions
function saveSessions() {
    localStorage.setItem(
        "chatSessions",
        JSON.stringify(sessions)
    );
}

// Save API key
saveKeyBtn.addEventListener("click", () => {
    const key = apiKeyInput.value.trim();

    if (!key) {
        statusDiv.textContent = "Please enter API key.";
        return;
    }

    localStorage.setItem("apiKey", key);
    statusDiv.textContent = "API key saved.";
});

apiKeyInput.value = localStorage.getItem("apiKey") || "";

// Get API key
function getHeaders() {
    const key = localStorage.getItem("apiKey");

    if (!key) {
        throw new Error("Please save your API key first.");
    }

    return {
        "Content-Type": "application/json",
        "X-API-Key": key
    };
}

// Create backend session
async function createSession() {
    try {
        const response = await fetch(
            `${API_URL}/sessions`,
            {
                method: "POST",
                headers: getHeaders()
            }
        );

        if (!response.ok) {
            throw new Error("Session creation failed: " + response.status);
        }

        const data = await response.json();

        const session = {
            id: data.session_id,
            title: "New Chat",
            messages: []
        };

        sessions.push(session);
        currentSession = session;

        saveSessions();
        renderSessions();
        renderMessages();

        return session;

    } catch (error) {
        statusDiv.textContent = error.message;
        throw error;
    }
}

// Display sessions
function renderSessions() {
    sessionList.innerHTML = "";

    sessions.forEach(session => {
        const button = document.createElement("button");

        button.textContent = session.title;

        button.addEventListener("click", () => {
            if (controller) return;

            currentSession = session;
            renderSessions();
            renderMessages();
        });

        sessionList.appendChild(button);
    });
}

// Display messages
function renderMessages() {
    messages.innerHTML = "";

    if (!currentSession) return;

    currentSession.messages.forEach(message => {
        const div = document.createElement("div");

        div.className =
            "message " +
            (message.role === "user"
                ? "user-message"
                : "ai-message");

        div.textContent = message.content;
        messages.appendChild(div);
    });

    messages.scrollTop = messages.scrollHeight;
}

// Send message
async function sendMessage() {
    const text = messageInput.value.trim();

    if (!text || controller) return;

    try {
        getHeaders();

        if (!currentSession) {
            await createSession();
        }

        const session = currentSession;

        session.messages.push({
            role: "user",
            content: text
        });

        if (session.messages.length === 1) {
            session.title = text.slice(0, 25);
        }

        const aiMessage = {
            role: "assistant",
            content: ""
        };

        session.messages.push(aiMessage);

        messageInput.value = "";

        saveSessions();
        renderSessions();
        renderMessages();

        const aiDiv = messages.lastElementChild;

        controller = new AbortController();

        sendBtn.disabled = true;
        stopBtn.disabled = false;

        statusDiv.textContent = "AI is thinking...";

        const response = await fetch(
            `${API_URL}/sessions/${session.id}/chat`,
            {
                method: "POST",
                headers: getHeaders(),
                body: JSON.stringify({
                    message: text
                }),
                signal: controller.signal
            }
        );

        if (response.status === 401) {
            throw new Error("Invalid API key.");
        }

        if (response.status === 404) {
            throw new Error("Chat session not found.");
        }

        if (response.status === 429) {
            throw new Error("Rate limit exceeded.");
        }

        if (!response.ok) {
            throw new Error("Server error: " + response.status);
        }

        if (!response.body) {
            throw new Error("Streaming unavailable.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        statusDiv.textContent = "Generating response...";

        while (true) {
            const result = await reader.read();

            if (result.done) break;

            aiMessage.content += decoder.decode(
                result.value,
                { stream: true }
            );

            aiDiv.textContent = aiMessage.content;
            messages.scrollTop = messages.scrollHeight;
        }

        aiMessage.content += decoder.decode();

        statusDiv.textContent = "Response completed.";

    } catch (error) {
        if (error.name === "AbortError") {
            statusDiv.textContent = "Generation stopped.";
        } else {
            const lastMessage = currentSession?.messages.at(-1);

            if (lastMessage?.role === "assistant" &&
                !lastMessage.content) {
                currentSession.messages.pop();
            }

            statusDiv.textContent = error.message;
            renderMessages();
        }

    } finally {
        controller = null;
        sendBtn.disabled = false;
        stopBtn.disabled = true;

        saveSessions();
        renderSessions();
    }
}

// Stop generating
stopBtn.addEventListener("click", () => {
    if (controller) {
        controller.abort();
    }
});

// New chat
newChatBtn.addEventListener("click", async () => {
    if (controller) return;

    await createSession();
});

// Send button
sendBtn.addEventListener("click", sendMessage);

// Enter key
messageInput.addEventListener("keydown", event => {
    if (event.key === "Enter") {
        sendMessage();
    }
});

// Load previous local sessions
renderSessions();

if (sessions.length > 0) {
    currentSession = sessions[sessions.length - 1];
    renderMessages();
}