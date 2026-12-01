#ifndef USERMGR_H
#define USERMGR_H

#include <stddef.h>

#define MAX_USERS    128
#define LOGIN_MAX    32
#define HASH_HEX_LEN 17
#define PATH_MAX_LEN 256
#define MAX_FAILED   3
#define MIN_PASSWORD 8

enum role { ROLE_USER = 0, ROLE_ADMIN = 1 };

typedef struct {
    char login[LOGIN_MAX];
    char pwhash[HASH_HEX_LEN];
    int role;
    int locked;
    int failed;
} user_t;

typedef struct {
    user_t users[MAX_USERS];
    size_t count;
    char path[PATH_MAX_LEN];
    int dirty;
} user_db_t;

extern user_db_t g_db;

#endif
