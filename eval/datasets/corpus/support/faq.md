# Customer Support FAQ

Answers to the questions Helio Systems customers ask most often.

## How do I reset my password

Open the Helio Dashboards sign-in page and choose Forgot password. A reset link is emailed and stays valid for 30 minutes. If your company uses single sign-on, reset the password with your identity provider instead.

## Why am I getting HTTP 429 from the Ingest Gateway

HTTP 429 means your tenant has gone over the limit of 5,000 events per second. Batch events, retry with exponential backoff, or ask your account manager about a higher limit on the Enterprise plan.

## How long do you keep my shipment data

Shipment events are kept for 90 days on the Standard plan and 400 days on the Enterprise plan. After that they are deleted from the Helio Data Lake.

## How do I set up single sign-on

Single sign-on is available on the Enterprise plan. Helio Dashboards supports Okta and Microsoft Entra ID. An administrator uploads the identity provider metadata under Settings, Security, SSO.

## Why are my delay forecasts not updating

The Forecast Engine retrains every Sunday and scores new shipments every 10 minutes. If forecasts stop updating, check that new events are reaching the Ingest Gateway and that your connector sync has not failed.

## How do I add a new connector

Open Connector Hub, choose Add connector, pick the system and enter its credentials. If your system is not among the 40 prebuilt connectors, submit a request on the connector request board.

## Can I export my data

Yes. Use Export in Helio Dashboards for CSV files of up to 1 million rows, or the Helio Query API for larger exports.

## Does the mobile app work without signal

Helio Mobile keeps working offline for up to 72 hours and syncs when the connection returns.

## What counts as a Priority 1 incident

A Priority 1 incident means production is down or unusable for most users. Priority 1 incidents get a first response within 1 hour, around the clock.

## Where can I see if there is an outage

Check the Status Page at status.helio.example. Incidents are posted within 15 minutes of detection, and you can subscribe to email alerts.

## How do I get a refund for downtime

If monthly uptime drops below 99.9 percent you can claim a service credit. Claims must be made within 30 days after the end of the month through the support portal.

## How do I add users

Administrators add users under Settings, Users. Each plan includes 25 users; extra seats are billed monthly.

## How do I rotate my API key

Generate a new key under Settings, API keys, update your integration, then revoke the old key. Keys are stored in Helio Vault and are never shown again after creation.

## Which browsers are supported

Helio Dashboards supports the latest two versions of Chrome, Edge, Firefox and Safari.
