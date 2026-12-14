# Helio Products

Every Helio Systems product, what it does, and what it depends on.

## Ingest Gateway

Ingest Gateway receives shipment events from customers over REST and Kafka. It accepts at most 5,000 events per second per tenant; extra events are rejected with HTTP 429. Ingest Gateway is written in Go. Ingest Gateway stores customer API keys in Helio Vault. Ingest Gateway writes every accepted event to the Helio Data Lake.

## Helio Data Lake

Helio Data Lake stores shipment events as Parquet files on object storage. Retention is 400 days on the Enterprise plan and 90 days on the Standard plan. Helio Data Lake is queried with SQL through the Helio Query API.

## Forecast Engine

Forecast Engine predicts delivery delays with gradient boosted tree models. Forecast Engine reads training data from the Helio Data Lake. The models are retrained every Sunday at 02:00 UTC. The accuracy target is a mean absolute error under 3.5 hours.

## Helio Dashboards

Helio Dashboards is the web application customers use to explore shipments. Helio Dashboards is built with React. Helio Dashboards supports single sign-on through Okta and Microsoft Entra ID. Helio Dashboards shows Forecast Engine outputs as delay risk scores.

## Connector Hub

Connector Hub provides 40 prebuilt connectors, including SAP, Oracle Transportation Management and Shopify. Connector Hub pushes the data it collects to the Ingest Gateway. A connector sync runs every 15 minutes by default.

## Helio Vault

Helio Vault stores secrets and encryption keys. Helio Vault is backed by a hardware security module. Keys in Helio Vault are rotated every 90 days.

## Helio Mobile

Helio Mobile is the iOS and Android app for drivers and dispatchers. Helio Mobile works offline for up to 72 hours. Helio Mobile uses the Helio Dashboards API to load shipments.

## Status Page

The Status Page at status.helio.example shows live incidents and uptime for every product. Incidents are posted within 15 minutes of detection.
