
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const messages = document.getElementById("messages");

const sendButton = document.getElementById("sendButton");
const clearButton = document.getElementById("clearChatBtn");

const apiStatusText = document.getElementById("apiStatusText");
const apiStatusDot = document.getElementById("apiStatusDot");

let requestInProgress = false;


// API STATUS

async function checkAPI() {

    try {

        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("API unavailable");
        }

        apiStatusText.textContent = "API connected";
        apiStatusDot.classList.add("online");
        apiStatusDot.classList.remove("offline");

    } catch (error) {

        apiStatusText.textContent = "API unavailable";
        apiStatusDot.classList.add("offline");
        apiStatusDot.classList.remove("online");

    }

}


// EMPTY STATE

function showEmptyState() {

    messages.replaceChildren();

    const empty = document.createElement("div");

    empty.className = "empty-state";

    const icon = document.createElement("div");
    icon.className = "empty-icon";
    icon.textContent = "✦";

    const title = document.createElement("h3");
    title.textContent = "Your conversation starts here";

    const description = document.createElement("p");
    description.textContent =
        "Ask a question about Machine Learning Essentials.";

    empty.append(icon, title, description);

    messages.appendChild(empty);

}


// MESSAGE CREATION

function appendMessage(role, text, sources = []) {

    messages.querySelector(".empty-state")?.remove();

    const message = document.createElement("div");

    message.className = `message ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "YOU" : "NL";

    const content = document.createElement("div");
    content.className = "message-content";

    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = role === "user" ? "YOU" : "NIDUSLAB AI";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;

    content.append(label, bubble);

    // SOURCE CITATIONS

    if (role === "assistant" && sources.length > 0) {

        const heading = document.createElement("div");

        heading.className = "source-heading";
        heading.textContent = "EVIDENCE SOURCES";

        content.appendChild(heading);

        sources.forEach(source => {

            const chip = document.createElement("div");
            chip.className = "source-chip";

            const title = document.createElement("strong");

            title.textContent =
                source.label || source.section || "Reference source";

            const details = document.createElement("span");

            const parts = [];

            if (source.section) {
                parts.push(source.section);
            }

            if (Number.isInteger(source.page)) {
                parts.push(`Page ${source.page}`);
            }

            if (source.type) {
                parts.push(source.type);
            }

            details.textContent = parts.join(" · ");

            chip.append(title, details);

            content.appendChild(chip);

        });

    }

    message.append(avatar, content);

    messages.appendChild(message);

    messages.scrollTop = messages.scrollHeight;

    return message;

}


// LOADING INDICATOR

function showLoading() {

    messages.querySelector(".empty-state")?.remove();

    const loader = document.createElement("div");

    loader.className = "message assistant";
    loader.id = "loadingMessage";

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "NL";

    const content = document.createElement("div");
    content.className = "message-content";

    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = "NIDUSLAB AI";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble loading-dots";
    bubble.textContent = "Searching PDF and verifying evidence...";

    content.append(label, bubble);

    loader.append(avatar, content);

    messages.appendChild(loader);

    messages.scrollTop = messages.scrollHeight;

}


// ASK BACKEND

async function sendQuestion(question) {

    question = question.trim();

    if (!question || requestInProgress) {
        return;
    }

    if (question.length > 2000) {
        appendMessage(
            "assistant",
            "Please keep your question within 2000 characters."
        );
        return;
    }

    requestInProgress = true;

    appendMessage("user", question);

    questionInput.value = "";
    questionInput.style.height = "auto";

    sendButton.disabled = true;
    clearButton.disabled = true;
    questionInput.disabled = true;

    showLoading();

    try {

        const response = await fetch("/ask", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                question: question
            })

        });


        const result = await response.json();

        if (!response.ok) {

            const detail = typeof result.detail === "string"
                ? result.detail
                : "The server could not process your request.";

            throw new Error(detail);

        }

        document.getElementById("loadingMessage")?.remove();

        appendMessage(
            "assistant",
            result.answer || "No answer was returned.",
            Array.isArray(result.sources) ? result.sources : []
        );


    } catch (error) {

        document.getElementById("loadingMessage")?.remove();

        appendMessage(
            "assistant",
            `Unable to process your question: ${error.message}`
        );

    } finally {

        requestInProgress = false;

        sendButton.disabled = false;
        clearButton.disabled = false;
        questionInput.disabled = false;

        questionInput.focus();

    }

}


// FORM SUBMISSION

chatForm.addEventListener("submit", function(event) {

    event.preventDefault();

    sendQuestion(questionInput.value);

});


// ENTER TO SEND

questionInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        chatForm.requestSubmit();

    }

});


// TEXTAREA AUTO RESIZE

questionInput.addEventListener("input", function() {

    questionInput.style.height = "auto";

    questionInput.style.height =
        Math.min(questionInput.scrollHeight, 130) + "px";

});


// SUGGESTED QUESTIONS

document.querySelectorAll("[data-question]").forEach(button => {

    button.addEventListener("click", function() {

        sendQuestion(button.dataset.question);

    });

});


// CLEAR CHAT

clearButton.addEventListener("click", function() {

    if (requestInProgress) {
        return;
    }

    showEmptyState();

    questionInput.value = "";
    questionInput.focus();

});


// INITIALIZATION

checkAPI();

