from configs.config import config
import json
import requests
import os
from dotenv import load_dotenv
from pathlib import Path

class MailService: 

    def sendMail(self, contactInfo):
        if len(contactInfo):
            return True
        return False

    def sendEmails(self):
        print(self.mails)
        #filter all the mails that are containing 
        url = "https://api.brevo.com/v3/smtp/email"
        api_key = os.getenv("BERVO_KEY")
        for mail in self.mails:
            if self.sendMail(mail["contact_info"]):
                toMails = []
                for toMail in mail["contact_info"]:
                    toMails.append({
                        "email": toMail["mail"],
                        "name" : toMail["recruiter_name"]
                    })
                body = {
                    "sender":{
                        "name": config["name"].split("_")[0] + " " + config["name"].split("_")[1],
                        "email": config["email"]
                    },
                    "to":[
                        *toMails
                    ],
                    "subject": mail["subject"],
                    "htmlContent": mail["mail_draft"]
                }
                headers = {
                    "api-key" : api_key,
                    "Content-Type": "application/json",
                    "accept": "application/json"
                }
                try:
                    response = requests.post(url, json=body, headers=headers)
                    response.raise_for_status()
                except Exception as err:
                    toMail["mail_sent"] = False
                    print(f"Other error occurred: {err}")
                else:
                    toMail["mail_sent"] = True
                    print(f"""Success! mail sent to job id {mail["job_id"]}""")
        

if __name__ == "__main__":
    load_dotenv()
    BASE_DIR = Path(__file__).resolve().parent.parent 
    OUTPUT_DIR = BASE_DIR / "output_files"
    folder_name = config["name"]
    folder_path = OUTPUT_DIR / folder_name / f"{folder_name}_output.json"
    mails=[]
    with open(folder_path, "r") as file:
        mails=json.load(file)
    service = MailService()
    service.mails= mails
    service.sendEmails()
    
