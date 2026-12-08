"""Response-header filtering shared by HTTP gateways."""


FORWARDED_HEADERS = ("content-type", "content-disposition", "www-authenticate", "retry-after")


def forwarded_headers(headers):
    return {name: headers[name] for name in FORWARDED_HEADERS if name in headers}
