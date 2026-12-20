FROM nginx:alpine
COPY site/ /usr/share/nginx/html/
COPY docker/40-chilitrack-website-id.sh /docker-entrypoint.d/40-chilitrack-website-id.sh
RUN chmod +x /docker-entrypoint.d/40-chilitrack-website-id.sh
# Last, so every change to the site also picks up Alpine's security updates.
# The two nginx modules are not loaded by our config.
RUN apk upgrade --no-cache && apk del --no-cache nginx-module-acme nginx-module-njs
EXPOSE 80
