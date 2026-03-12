import re


def code_format(text: str) -> str:
    """Wrap triple-backtick code blocks in <pre><code> tags."""
    return re.sub(
        r'```(\w+)?\n(.*?)```',
        lambda m: f'<pre><code>{m.group(2)}</code></pre>',
        text,
        flags=re.DOTALL
    )
