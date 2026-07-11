"""
Wildlife Intrusion Detection - Alert System
Sends SMS alerts via Twilio and optional Telegram notifications
"""

import os
from dotenv import load_dotenv
import requests
from datetime import datetime

load_dotenv()

def send_twilio_alert(class_name, confidence, timestamp, image_path=None):
    """Send SMS alert using Twilio API"""
    
    account_sid = os.getenv('TWILIO_ACCOUNT_SID')
    auth_token = os.getenv('TWILIO_AUTH_TOKEN')
    from_number = os.getenv('TWILIO_PHONE_NUMBER')
    to_number = os.getenv('ALERT_PHONE_NUMBER')
    
    if not all([account_sid, auth_token, from_number, to_number]):
        print("⚠️ Twilio credentials not configured. SMS not sent.")
        return False
    
    try:
        from twilio.rest import Client
        client = Client(account_sid, auth_token)
        
        message_body = f"""
🚨 WILDLIFE INTRUSION ALERT
Animal: {class_name}
Confidence: {confidence:.2%}
Time: {timestamp}
Action: Animal crossed forest boundary. Please alert local communities.
"""
        
        message = client.messages.create(
            body=message_body,
            from_=from_number,
            to=to_number
        )
        
        print(f"📱 SMS sent! SID: {message.sid}")
        return True
        
    except Exception as e:
        print(f"❌ SMS failed: {e}")
        return False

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
Action: Animal crossed forest boundary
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
    
    # Try Twilio SMS
    send_twilio_alert(class_name, confidence, timestamp, image_path)
    
    # Try Telegram
    send_telegram_alert(class_name, confidence, timestamp, image_path)
    
    # Log to file
    log_entry = f"{timestamp} | {class_name} | {confidence:.2f} | {image_path}\n"
    with open('outputs/alert_log.txt', 'a') as f:
        f.write(log_entry)
    
    return True

if __name__ == '__main__':
    # Test the alert system
    send_alert('Elephant', 0.92, datetime.now().isoformat())