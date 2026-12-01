#ifndef AUDIT_H
#define AUDIT_H

int audit_open(const char *path);
void audit_log(const char *event, const char *login);
void audit_close(void);

#endif
