import subprocess


def bash(command: str) -> str:
    """执行 PowerShell 指令，返回文本结果。"""
    script = (
        "[Console]::OutputEncoding = "
        "[System.Text.UTF8Encoding]::new($false);\n"
        + command.strip()
    )

    result = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=".",
    )

    if result.returncode != 0:
        raise subprocess.SubprocessError(result.stderr)

    return result.stdout
if __name__=="__main__":
    while True:
        command = input(">>> ")
        if command == "exit":
            break
        try:
            print(bash(command))
        except subprocess.SubprocessError as e:
            print(e)