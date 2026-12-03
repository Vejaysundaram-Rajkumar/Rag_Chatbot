const messages = document.getElementById('messages');
const form = document.getElementById('chatForm');
const input = document.getElementById('queryInput');
const sendButton = document.getElementById('sendButton');

function addMessage(text, who) {
  const bubble = document.createElement('div');
  bubble.className = `message ${who}`;
  bubble.textContent = text;
  messages.appendChild(bubble);
  messages.scrollTop = messages.scrollHeight;
  return bubble;
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (!query) return;

  addMessage(query, 'user');
  input.value = '';
  sendButton.disabled = true;
  const pending = addMessage('Thinking...', 'bot');

  try {
    const response = await fetch('/api/rag', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    const data = await response.json();
    if (response.ok) {
      pending.textContent = data.answer;
    } else {
      pending.textContent = typeof data.detail === 'string' ? data.detail : 'Something went wrong.';
    }
  } catch (error) {
    pending.textContent = 'Could not reach the server.';
  } finally {
    sendButton.disabled = false;
    input.focus();
  }
});
