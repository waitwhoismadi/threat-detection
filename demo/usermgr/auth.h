#ifndef AUTH_H
#define AUTH_H

#include "usermgr.h"

#define AUTH_FAIL (-1)

typedef struct {
    char login[LOGIN_MAX];
    int role;
    int active;
} session_t;

void auth_hash_password(const char *password, char out[HASH_HEX_LEN]);
int auth_check_password(const char *login, const char *password);
int auth_login(const char *login, const char *password, session_t *s);
void auth_logout(session_t *s);
int auth_change_password(const session_t *s, const char *old_pw, const char *new_pw);

#endif
