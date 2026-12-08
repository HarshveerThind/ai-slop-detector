// The backend on AWS (CloudFront in front of EC2). For local development, change
// this to "http://localhost:8000" and add "http://localhost:8000/*" to
// host_permissions in manifest.json. No secrets here.
const API_BASE = "https://d2j1p7mx60szmz.cloudfront.net";
