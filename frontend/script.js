const apiUrl = document.getElementById("apiUrl");
const apiKey = document.getElementById("apiKey");
const connectionStatus = document.getElementById("connectionStatus");


const agentSessionId = createSessionId();
const knowledgeSessionId = createSessionId();


function createSessionId() {
    if (window.crypto && window.crypto.randomUUID) {
        return window.crypto.randomUUID();
    }


    return Date.now().toString();
}


function getBaseUrl() {
    return apiUrl.value.trim().replace(/\/+$/, "");
}


function getHeaders() {
    const headers = {};


    const key = apiKey.value.trim();


    if (key) {
        headers["X-API-Key"] = key;
    }


    return headers;
}


function addMessage(container, role, content) {
    const message = document.createElement("div");
    message.className = `message ${role}`;


    const heading = document.createElement("strong");


    heading.textContent =
        role === "user" ? "You" :
            role === "assistant" ? "Enterprise AI" : "System";


    const paragraph = document.createElement("p");
    paragraph.textContent = content;


    message.appendChild(heading);
    message.appendChild(paragraph);


    container.appendChild(message);
    container.scrollTop = container.scrollHeight;


    return paragraph;
}


function setConnectionStatus(status) {
    connectionStatus.textContent = status;
}



const navigationButtons = document.querySelectorAll(".nav-button");


navigationButtons.forEach(button => {
    button.addEventListener("click", function () {
        const pageId = this.dataset.page;


        document.querySelectorAll(".page").forEach(page => {
            page.classList.remove("active");
        });


        document.getElementById(pageId).classList.add("active");


        navigationButtons.forEach(item => {
            item.classList.remove("active");
        });


        this.classList.add("active");


        if (pageId === "agentPage") {
            document.getElementById("pageTitle").textContent =
                "Business Agent";


            document.getElementById("pageDescription").textContent =
                "Your enterprise business assistant";
        } else {
            document.getElementById("pageTitle").textContent =
                "Knowledge Assistant";


            document.getElementById("pageDescription").textContent =
                "Ask questions about internal company documents";
        }
    });
});



const agentForm = document.getElementById("agentForm");
const agentInput = document.getElementById("agentInput");
const agentMessages = document.getElementById("agentMessages");
const agentActivity = document.getElementById("agentActivity");
const agentSend = document.getElementById("agentSend");
const approvals = document.getElementById("approvals");



agentForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    const message = agentInput.value.trim();

    if (!message) {
        return;
    }


    addMessage(agentMessages, "user", message);


    agentInput.value = "";
    agentSend.disabled = true;


    agentActivity.textContent = "Agent is working...";
    setConnectionStatus("Connecting...");


    try {
        const response = await fetch(
            `${getBaseUrl()}/agent/run`,
            {
                method: "POST",


                headers: {
                    ...getHeaders(),
                    "Content-Type": "application/json"
                },


                body: JSON.stringify({
                    message: message,
                    session_id: agentSessionId
                })
            }
        );


        const result = await response.json();


        if (!response.ok) {
            throw new Error(
                result.detail || "Agent request failed."
            );
        }


        addMessage(
            agentMessages,
            "assistant",
            result.answer || "The agent returned no answer."
        );


        agentActivity.textContent =
            `Completed in ${result.iterations ?? "unknown"} reasoning steps.`;


        showApprovals(result.pending_actions || []);


        setConnectionStatus("Connected");


    } catch (error) {


        addMessage(
            agentMessages,
            "assistant",
            `Error: ${error.message}`
        );


        agentActivity.textContent = "Request failed.";
        setConnectionStatus("Connection error");


    } finally {


        agentSend.disabled = false;
        agentInput.focus();


    }
});



function showApprovals(items) {


    if (!items || items.length === 0) {
        return;
    }


    const emptyMessage = approvals.querySelector(".empty-message");


    if (emptyMessage) {
        emptyMessage.remove();
    }


    items.forEach(item => {


        const card = document.createElement("div");
        card.className = "approval-card";


        const title = document.createElement("strong");
        title.textContent = item.action_type || "Business action";


        const description = document.createElement("p");
        description.textContent =
            item.message || "This action requires your approval.";


        const approveButton = document.createElement("button");
        approveButton.type = "button";
        approveButton.className = "approve";
        approveButton.textContent = "Approve";


        const rejectButton = document.createElement("button");
        rejectButton.type = "button";
        rejectButton.className = "reject";
        rejectButton.textContent = "Reject";


        approveButton.addEventListener("click", function () {
            resolveApproval(item.action_id, true, card);
        });


        rejectButton.addEventListener("click", function () {
            resolveApproval(item.action_id, false, card);
        });


        card.appendChild(title);
        card.appendChild(description);
        card.appendChild(approveButton);
        card.appendChild(rejectButton);


        approvals.appendChild(card);


    });
}




async function resolveApproval(actionId, approved, card) {


    if (!actionId) {
        agentActivity.textContent = "Approval ID is missing.";
        return;
    }


    try {


        agentActivity.textContent = "Processing approval...";


        const response = await fetch(
            `${getBaseUrl()}/agent/approve/${encodeURIComponent(actionId)}`,
            {
                method: "POST",


                headers: {
                    ...getHeaders(),
                    "Content-Type": "application/json"
                },


                body: JSON.stringify({
                    approved: approved
                })
            }
        );


        const result = await response.json();


        if (!response.ok) {
            throw new Error(
                result.detail || "Approval request failed."
            );
        }


        if (!result.success) {
            throw new Error(result.error || "Approval failed.");
        }


        card.remove();


        agentActivity.textContent =
            approved ? "Action approved." : "Action rejected.";


        if (approvals.querySelectorAll(".approval-card").length === 0) {
            approvals.innerHTML =
                '<p class="empty-message">No pending approvals.</p>';
        }


    } catch (error) {


        agentActivity.textContent = error.message;


    }
}



const knowledgeForm = document.getElementById("knowledgeForm");
const knowledgeInput = document.getElementById("knowledgeInput");
const knowledgeMessages = document.getElementById("knowledgeMessages");
const knowledgeActivity = document.getElementById("knowledgeActivity");
const knowledgeSend = document.getElementById("knowledgeSend");




knowledgeForm.addEventListener("submit", async function (event) {

    event.preventDefault();


    const question = knowledgeInput.value.trim();


    if (!question) {
        return;
    }


    addMessage(knowledgeMessages, "user", question);


    knowledgeInput.value = "";
    knowledgeSend.disabled = true;


    knowledgeActivity.textContent = "Searching company documents...";
    setConnectionStatus("Connecting...");


    let assistantParagraph = null;


    try {


        const response = await fetch(
            `${getBaseUrl()}/chat`,
            {
                method: "POST",


                headers: {
                    ...getHeaders(),
                    "Content-Type": "application/json"
                },


                body: JSON.stringify({
                    question: question,
                    session_id: knowledgeSessionId
                })
            }
        );


        if (!response.ok) {


            const errorText = await response.text();


            let errorMessage = errorText;


            try {
                const errorData = JSON.parse(errorText);
                errorMessage = errorData.detail || errorText;
            } catch {
                // Keep the original error text.
            }


            throw new Error(errorMessage || "Knowledge Assistant request failed.");
        }


        if (!response.body) {
            throw new Error("Streaming response is not available.");
        }


        assistantParagraph = addMessage(
            knowledgeMessages,
            "assistant",
            ""
        );


        knowledgeActivity.textContent = "Receiving answer...";


        const reader = response.body.getReader();
        const decoder = new TextDecoder();


        let completedText = "";


        while (true) {


            const result = await reader.read();


            if (result.done) {
                break;
            }


            const chunk = decoder.decode(result.value, {
                stream: true
            });


            completedText += chunk;
            assistantParagraph.textContent = completedText;


            knowledgeMessages.scrollTop =
                knowledgeMessages.scrollHeight;
        }


        completedText += decoder.decode();


        assistantParagraph.textContent = completedText;


        if (!completedText.trim()) {
            assistantParagraph.textContent =
                "The Knowledge Assistant returned an empty answer.";
        }


        knowledgeActivity.textContent = "Answer completed.";
        setConnectionStatus("Connected");


    } catch (error) {


        if (assistantParagraph) {
            assistantParagraph.textContent =
                `Error: ${error.message}`;
        } else {
            addMessage(
                knowledgeMessages,
                "assistant",
                `Error: ${error.message}`
            );
        }


        knowledgeActivity.textContent = "Request failed.";
        setConnectionStatus("Connection error");


    } finally {

        knowledgeSend.disabled = false;
        knowledgeInput.focus();


    }
});