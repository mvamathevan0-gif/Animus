export default async function handler(req, res) {
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method not allowed' });
  }

  const { prompt, provider = 'gemini' } = req.body;

  if (!prompt) {
    return res.status(400).json({ error: 'Prompt is required' });
  }

  try {
    // --- GROQ HANDLER ---
    if (provider === 'groq') {
      const response = await fetch('https://groq.com', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${process.env.GROQ_API_KEY}`
        },
        body: JSON.stringify({
          model: 'llama-3.3-70b-versatile',
          messages: [{ role: 'user', content: prompt }]
        })
      });

      const data = await response.json();
      if (!response.ok) return res.status(response.status).json(data);

      return res.status(200).json({
        reply: data.choices[0].message.content
      });
    }

    // --- GEMINI HANDLER (Default) ---
    const response = await fetch(
      `https://googleapis.com{process.env.GEMINI_API_KEY}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contents: [{ parts: [{ text: prompt }] }]
        })
      }
    );

    const data = await response.json();
    if (!response.ok) return res.status(response.status).json(data);

    return res.status(200).json({
      reply: data.candidates[0].content.parts[0].text
    });

  } catch (error) {
    return res.status(500).json({ error: 'Server error communicating with AI provider' });
  }
}
