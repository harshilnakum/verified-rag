# Orbit API Limits

## Rate limits

The Free plan allows 60 requests per minute. The Pro plan allows 600 requests per minute. The Business plan allows 3,000 requests per minute. Requests over the limit receive an error and should be retried later.

## Upload size

On the Pro plan a single upload can be up to 5 GB. On the Business plan a single upload can be up to 50 GB.

## Free storage

The Free plan includes 15 GB of storage in total.

## Webhooks

A webhook that fails is retried 5 times with exponential backoff. After the fifth failure the webhook is paused and the owner gets an email.
