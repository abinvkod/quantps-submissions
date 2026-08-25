import json
import os

def export_full_chat():
    log_path = "/home/lazarus/.gemini/antigravity-cli/brain/f1ac09a9-63cd-4b4f-b061-6cb24771b984/.system_generated/logs/transcript.jsonl"
    out_path = "/home/lazarus/Documents/quant/full_conversation_history.md"
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
        
    with open(out_path, 'w') as out_file:
        out_file.write("# Complete Quant Feature Forensics - Chat History\n\n")
        
        for line in lines:
            try:
                data = json.loads(line)
                step_type = data.get('type')
                content = data.get('content', '')
                
                if step_type == 'USER_INPUT':
                    # The content usually contains XML tags like <USER_REQUEST>, let's clean it up slightly if needed,
                    # or just output the raw content to be "word for word".
                    out_file.write(f"## 👤 USER:\n{content}\n\n")
                    out_file.write("---\n\n")
                    
                elif step_type == 'PLANNER_RESPONSE':
                    if content and content.strip():
                        out_file.write(f"## 🤖 QUANT AI:\n{content}\n\n")
                        out_file.write("---\n\n")
            except Exception as e:
                continue
                
    print(f"Chat history successfully exported to {out_path}")

if __name__ == "__main__":
    export_full_chat()
