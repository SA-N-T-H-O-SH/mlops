"""
Wildlife Intrusion Detection - Alert System
Sends Telegram notifications
"""

import os
from dotenv import load_dotenv
import requests
from datetime import datetime

load_dotenv()

def send_telegram_alert(class_name, confidence, timestamp, image_path=None):
    """Send alert via Telegram Bot"""
    
    bot_token = os.getenv('TELEGRAM_BOT_TOKEN')
    chat_id = os.getenv('TELEGRAM_CHAT_ID')
    
    if not bot_token or not chat_id:
        print("⚠️ Telegram credentials not configured.")
        return False
    
    try:
        message = f"""
🚨 *WILDLIFE INTRUSION ALERT*
Animal: *{class_name}*
Confidence: `{confidence:.2%}`
Time: `{timestamp}`
Action: Wild animal detected
"""
        
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        payload = {
            'chat_id': chat_id,
            'text': message,
            'parse_mode': 'Markdown'
        }
        
        response = requests.post(url, json=payload)
        
        # Send image if available
        if image_path and os.path.exists(image_path):
            url_photo = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
            with open(image_path, 'rb') as f:
                files = {'photo': f}
                data = {'chat_id': chat_id, 'caption': f'Intrusion: {class_name}'}
                requests.post(url_photo, files=files, data=data)
        
        print(f"📨 Telegram alert sent!")
        return True
        
    except Exception as e:
        print(f"❌ Telegram failed: {e}")
        return False

def send_alert(class_name, confidence, timestamp, image_path=None):
    """Send alert through all configured channels"""
    
    print(f"\n📢 Sending alert for {class_name}...")
    
    # Try Telegram
    send_telegram_alert(class_name, confidence, timestamp, image_path)
    
    # Log to file
    log_entry = f"{timestamp} | {class_name} | {confidence:.2f} | {image_path}\n"
    with open('outputs/alert_log.txt', 'a') as f:
        f.write(log_entry)
    
    return True

if __name__ == '__main__':
    # Test the alert system
    send_alert('wolf', 0.92, datetime.now().isoformat())